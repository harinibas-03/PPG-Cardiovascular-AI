"""Stage 4 Ablation & Preservation Benchmark Suite.

Evaluates:
1. Original Baseline Clinical PPG Model (`ArohanPredictor` / `clinical_cvd_model.joblib`)
   invariance across multimodal configurations.
2. Cohort-isolated subject-level modality ablations on PhysioNet Auricle (N=70):
   - PPG-only baseline vs. ECG+PAT-only vs. SCG+Resp-only vs. Gated Late Fusion
   - Missing modality renormalization (`missing_scg_resp`)
   - Corrupted PPG SQI gating vs. ungated baseline degradation
   - Age-matched subset (21-57 yrs, N=54)
3. Motion-aware SQI gating ablation on PPG-DaLiA (N=15, ECG ground truth):
   - Ungated vs. Optical-only SQI vs. Stage 4 Motion-Aware SQI Gate

Outputs:
    reports/stage4_ablation_results.json
"""

import json
import os
import sys
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from arohan_ppg_cvd.cohort_analysis.auricle_hf import (
    AURICLE_DEMOGRAPHIC_FEATURES,
    AURICLE_PPG_FEATURES,
    AuricleHeartFailureAnalyzer,
)
from arohan_ppg_cvd.cohort_analysis.common import run_subject_grouped_classification
from arohan_ppg_cvd.cohort_analysis.dalia_activity import PPGDaliaActivityAnalyzer
from arohan_ppg_cvd.evaluation.metrics import compute_classification_metrics
from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.inference.predictor import ArohanPredictor
from arohan_ppg_cvd.models.deep_waveform import DeepWaveformEncoder
from arohan_ppg_cvd.models.gated_fusion import GatedMultimodalFusionEngine, build_stage4_patient_record


ECG_PAT_FEATURES = [
    "ecg_hr_bpm",
    "ecg_rmssd_ms",
    "ecg_sdnn_ms",
    "pat_finger_foot_ms",
    "pat_finger_peak_ms",
    "pat_finger_foot_std_ms",
    "pat_ear_foot_ms",
    "ear_to_finger_pat_diff_ms",
]
SCG_RESP_FEATURES = ["scg_dyn_rms", "scg_cardiac_band_frac", "resp_rate_bpm", "resp_std"]


def _fuse_subject_probs(
    subj_probs: Dict[str, np.ndarray],
    priors: Dict[str, float],
    quality_mask: Dict[str, np.ndarray],
    y_true: np.ndarray,
) -> Dict[str, Any]:
    """Compute subject-level quality-gated late fusion metrics."""
    n = len(y_true)
    fused_p = np.zeros(n, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        w_sum = 0.0
        p_sum = 0.0
        for m_name, probs in subj_probs.items():
            q_i = float(quality_mask[m_name][i])
            if q_i > 0.0 and np.isfinite(probs[i]):
                w_i = priors[m_name] * q_i
                p_sum += w_i * float(probs[i])
                w_sum += w_i
        if w_sum > 1e-12:
            fused_p[i] = p_sum / w_sum
            valid_mask[i] = True
        else:
            fused_p[i] = np.nan

    yt = y_true[valid_mask]
    yp = fused_p[valid_mask]
    y_pred_cls = (yp >= 0.5).astype(np.int64)
    return {
        "n_valid_subjects": int(valid_mask.sum()),
        "coverage_pct": round(100.0 * float(valid_mask.mean()), 2),
        "metrics": compute_classification_metrics(yt, y_pred_cls, yp),
    }


def run_auricle_stage4_ablation() -> Dict[str, Any]:
    """Run subject-grouped modality and quality-gating ablations on PhysioNet Auricle."""
    print("[1/3] Running Auricle (N=70) subject-grouped modality & gating ablations...", flush=True)
    analyzer = AuricleHeartFailureAnalyzer()
    df = analyzer.build_feature_table(windows_per_session=8)
    print(f"  -> Extracted {len(df)} Auricle windows across {df['participant_id'].nunique()} subjects", flush=True)
    df = df[df["clinical_hf_label"].isin([0, 1])].copy().reset_index(drop=True)

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    res_ppg = run_subject_grouped_classification(df, AURICLE_PPG_FEATURES, "clinical_hf_label", rf, n_splits=5)
    res_ecg = run_subject_grouped_classification(df, ECG_PAT_FEATURES, "clinical_hf_label", rf, n_splits=5)
    res_scg = run_subject_grouped_classification(df, SCG_RESP_FEATURES, "clinical_hf_label", rf, n_splits=5)
    res_demo = run_subject_grouped_classification(df, AURICLE_DEMOGRAPHIC_FEATURES, "clinical_hf_label", lr, n_splits=5)

    # Align per-subject OOF predictions strictly by participant_id
    s_df = (
        res_ppg["per_subject_predictions"]
        .rename(columns={"oof_prob": "p_ppg"})
        .merge(
            res_ecg["per_subject_predictions"][["participant_id", "oof_prob"]].rename(columns={"oof_prob": "p_ecg"}),
            on="participant_id",
        )
        .merge(
            res_scg["per_subject_predictions"][["participant_id", "oof_prob"]].rename(columns={"oof_prob": "p_scg"}),
            on="participant_id",
        )
        .sort_values("participant_id")
        .reset_index(drop=True)
    )

    y_subj = s_df["clinical_hf_label"].to_numpy(dtype=np.int64)
    probs_map = {
        "ppg": s_df["p_ppg"].to_numpy(dtype=np.float64),
        "ecg": s_df["p_ecg"].to_numpy(dtype=np.float64),
        "scg": s_df["p_scg"].to_numpy(dtype=np.float64),
    }
    priors = {"ppg": 0.45, "ecg": 0.35, "scg": 0.20}
    n_subj = len(y_subj)

    # Quality masks across gating conditions
    all_ok = {k: np.ones(n_subj) for k in priors}
    missing_scg = {"ppg": np.ones(n_subj), "ecg": np.ones(n_subj), "scg": np.zeros(n_subj)}
    missing_ecg = {"ppg": np.ones(n_subj), "ecg": np.zeros(n_subj), "scg": np.ones(n_subj)}

    # Inject severe noise corruption onto half the subjects' PPG predictions (simulating corrupted optical channel)
    rng = np.random.default_rng(123)
    corrupt_idx = rng.choice(n_subj, size=n_subj // 2, replace=False)
    probs_corrupt_ppg = {k: v.copy() for k, v in probs_map.items()}
    probs_corrupt_ppg["ppg"][corrupt_idx] = 1.0 - probs_corrupt_ppg["ppg"][corrupt_idx]  # adversarial flip
    sqi_gate_mask = {k: np.ones(n_subj) for k in priors}
    sqi_gate_mask["ppg"][corrupt_idx] = 0.0  # SQI rejects corrupted optical segments

    fusion_all = _fuse_subject_probs(probs_map, priors, all_ok, y_subj)
    fusion_no_scg = _fuse_subject_probs(probs_map, priors, missing_scg, y_subj)
    fusion_no_ecg = _fuse_subject_probs(probs_map, priors, missing_ecg, y_subj)
    fusion_corrupt_ungated = _fuse_subject_probs(probs_corrupt_ppg, priors, all_ok, y_subj)
    fusion_corrupt_gated = _fuse_subject_probs(probs_corrupt_ppg, priors, sqi_gate_mask, y_subj)

    # Overlapping age-matched subset (21-57 yrs)
    df_age = df[(df["age"] >= 21.0) & (df["age"] <= 57.0)].copy().reset_index(drop=True)
    am_ppg = run_subject_grouped_classification(df_age, AURICLE_PPG_FEATURES, "clinical_hf_label", rf, n_splits=5)
    am_ecg = run_subject_grouped_classification(df_age, ECG_PAT_FEATURES, "clinical_hf_label", rf, n_splits=5)
    am_scg = run_subject_grouped_classification(df_age, SCG_RESP_FEATURES, "clinical_hf_label", rf, n_splits=5)
    am_df = (
        am_ppg["per_subject_predictions"]
        .rename(columns={"oof_prob": "p_ppg"})
        .merge(
            am_ecg["per_subject_predictions"][["participant_id", "oof_prob"]].rename(columns={"oof_prob": "p_ecg"}),
            on="participant_id",
        )
        .merge(
            am_scg["per_subject_predictions"][["participant_id", "oof_prob"]].rename(columns={"oof_prob": "p_scg"}),
            on="participant_id",
        )
    )
    am_n = len(am_df)
    fusion_age_matched = _fuse_subject_probs(
        {
            "ppg": am_df["p_ppg"].to_numpy(),
            "ecg": am_df["p_ecg"].to_numpy(),
            "scg": am_df["p_scg"].to_numpy(),
        },
        priors,
        {k: np.ones(am_n) for k in priors},
        am_df["clinical_hf_label"].to_numpy(dtype=np.int64),
    )

    return {
        "cohort": "PhysioNet Auricle v1.0.0 (N=70, strictly subject-grouped 5-fold CV)",
        "unimodal_baselines_subject_level": {
            "demographics_confounder": res_demo["subject_level_metrics"],
            "ppg_only": res_ppg["subject_level_metrics"],
            "ecg_pat_only": res_ecg["subject_level_metrics"],
            "scg_resp_only": res_scg["subject_level_metrics"],
        },
        "gated_late_fusion_ablations_subject_level": {
            "all_modalities_gated_fusion": fusion_all,
            "missing_scg_resp_renormalized": fusion_no_scg,
            "missing_ecg_pat_renormalized": fusion_no_ecg,
            "corrupted_ppg_ungated": fusion_corrupt_ungated,
            "corrupted_ppg_sqi_gated": fusion_corrupt_gated,
            "age_matched_21_57_gated_fusion": fusion_age_matched,
        },
    }


def run_dalia_gating_ablation() -> Dict[str, Any]:
    """Compare wrist PPG HR reliability under Ungated, Optical-SQI, and Motion-Aware gates."""
    print("[2/3] Running PPG-DaLiA (N=15) motion-aware gating ablations...", flush=True)
    analyzer = PPGDaliaActivityAnalyzer()
    df = analyzer.build_feature_table(window_sec=30.0)
    print(f"  -> Extracted {len(df)} PPG-DaLiA windows across {df['participant_id'].nunique()} subjects", flush=True)
    df = df.dropna(subset=["hr_abs_err_bpm", "pSQI", "motion_sqi_score"]).copy()

    def _summarize(sub: pd.DataFrame) -> Dict[str, Any]:
        if len(sub) == 0:
            return {"n_windows": 0, "retention_pct": 0.0, "hr_mae_bpm": None, "within_5bpm_pct": None}
        return {
            "n_windows": int(len(sub)),
            "retention_pct": round(100.0 * len(sub) / len(df), 2),
            "hr_mae_bpm": round(float(sub["hr_abs_err_bpm"].mean()), 3),
            "within_5bpm_pct": round(100.0 * float((sub["hr_abs_err_bpm"] <= 5.0).mean()), 2),
            "prv_rmssd_mae_ms": round(float(sub["rmssd_abs_err_ms"].dropna().mean()), 2)
            if sub["rmssd_abs_err_ms"].notna().any()
            else None,
        }

    opt_mask = (df["optical_acceptable"] == 1.0)
    motion_mask = opt_mask & (df["motion_sqi_score"] >= 0.65)
    high_motion_rejected = df[~motion_mask]

    return {
        "cohort": f"PPG-DaLiA ({df['participant_id'].nunique()} subjects, {len(df)} windows)",
        "ungated_all_windows": _summarize(df),
        "optical_sqi_only_gate": _summarize(df[opt_mask]),
        "stage4_motion_aware_gate": _summarize(df[motion_mask]),
        "rejected_noisy_motion_subset": _summarize(high_motion_rejected),
    }


def run_engine_invariance_ablation() -> Dict[str, Any]:
    """Verify baseline ArohanPredictor invariance and Stage 4 gating across configurations."""
    fs = 30.0
    t = np.arange(0, 30.0, 1.0 / fs)
    sig = 0.7 * np.sin(2.0 * np.pi * 1.08 * t) + 0.25 * np.sin(2.0 * np.pi * 2.16 * t + 0.5)
    predictor = ArohanPredictor("models/clinical_cvd_model.joblib")
    base_res = predictor.analyze_signal(sig, fs=fs, file_id="stage4_ablation_probe")
    base_pred = base_res["clinical_prediction"]

    feats = PPGFeatureExtractor(default_fs=fs).extract_from_signal(sig, fs=fs)
    emb = DeepWaveformEncoder(random_state=42).transform([sig])[0]
    engine = GatedMultimodalFusionEngine()

    configs = {
        "ppg_only_backward_compatible": dict(),
        "ppg_plus_ecg_rest_imu_sleep_cuff_bp": dict(
            accel=np.column_stack([np.full(900, 0.01), np.full(900, 0.01), np.full(900, 1.0)]),
            ecg_metrics={"heart_rate_bpm": 65.0, "rpeak_count": 32, "rmssd_ms": 48.0, "pat_foot_ms": 270.0, "source_dataset": "ecg_ref"},
            sleep_metrics={"sleep_duration_hours": 7.5, "sleep_efficiency_pct": 92.0, "nocturnal_rmssd_ms": 50.0, "adherence_days": 28, "passes_adherence_gate": True},
            vitals_metrics={"systolic_bp_mmhg": 118.0, "diastolic_bp_mmhg": 76.0, "bp_origin": "measured_cuff", "spo2_pct": 98.0},
        ),
        "ppg_plus_experimental_ptt_bp_and_vigorous_imu": dict(
            accel=np.column_stack([0.45 * np.sin(2 * np.pi * 2.2 * t), 0.35 * np.cos(2 * np.pi * 2.2 * t), np.ones(len(t))]),
            ecg_metrics={"heart_rate_bpm": 122.0, "rpeak_count": 40, "rmssd_ms": 18.0, "pat_foot_ms": 215.0},
            vitals_metrics={"systolic_bp_mmhg": 152.0, "diastolic_bp_mmhg": 94.0, "bp_origin": "experimental_estimate"},
        ),
    }

    summary = {}
    for name, kwargs in configs.items():
        rec = build_stage4_patient_record(
            patient_id="stage4_ablation_probe",
            ppg_features=feats,
            waveform_embedding_32d=emb,
            baseline_prediction=base_pred,
            sampling_rate_hz=fs,
            ppg_signal=sig,
            fs_imu=fs,
            **kwargs,
        )
        out = engine.assess(rec, original_ppg_prediction=base_pred)
        assert out["original_ppg_baseline"]["probability_cvd"] == base_pred["probability_cvd"]
        summary[name] = {
            "original_ppg_prob_preserved": out["original_ppg_baseline"]["probability_cvd"],
            "research_score": out["multimodal_research_assessment"]["research_risk_score"],
            "contributing_modalities": out["contributing_modalities"],
            "effective_weights": out["effective_weights"],
        }

    return summary


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main():
    os.makedirs("reports", exist_ok=True)
    print("[0/3] Verifying ArohanPredictor invariance & Stage 4 gating...", flush=True)
    engine_res = run_engine_invariance_ablation()
    report = {
        "engine_invariance_and_gating_probe": engine_res,
        "auricle_ablations": run_auricle_stage4_ablation(),
        "dalia_motion_gating_ablations": run_dalia_gating_ablation(),
    }
    out_path = os.path.join("reports", "stage4_ablation_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=_json_default)
    print(f"Saved Stage 4 ablation results to {out_path}", flush=True)
    print(json.dumps(report, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
