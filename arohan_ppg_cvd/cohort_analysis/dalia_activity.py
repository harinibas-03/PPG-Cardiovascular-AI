"""
Module 4: PPG-DaLiA Activity, Motion-Quality & ECG-Benchmarked Reliability Analysis
=====================================================================================
Independently extends Stage 2 analysis on PPG-DaLiA (15 subjects, ~36 hours,
8 daily life activities + transitions) using strict Leave-One-Subject-Out (LOSO)
validation:
1. Motion-intensity reliability curves (HR & PRV error vs ACC dynamic RMS).
2. Wrist-only HR reliability classifier (`|HR_err| <= 5 BPM`) benchmarked
   against legacy single-channel optical SQI.
3. Wrist-only HR error regressor (`|HR_err|` BPM).
4. Subject-grouped activity recognition benchmark (ACC-only vs ACC + PPG + EDA + TEMP).
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from arohan_ppg_cvd.adapters import PPGDaliaAdapter
from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.features.hrv_stats import extract_hrv_features
from arohan_ppg_cvd.preprocessing.filters import clean_ppg_signal
from arohan_ppg_cvd.preprocessing.normalization import normalize_signal
from arohan_ppg_cvd.preprocessing.segmentation import detect_systolic_peaks
from arohan_ppg_cvd.preprocessing.sqi import evaluate_motion_aware_quality
from arohan_ppg_cvd.cohort_analysis.common import (
    run_subject_grouped_classification,
    run_subject_grouped_regression,
)


WRIST_OPTICAL_SQI_ONLY = ["pSQI", "kSQI", "sSQI", "perfusion_index"]
WRIST_MOTION_SQI_FEATURES = WRIST_OPTICAL_SQI_ONLY + [
    "acc_dyn_rms_g",
    "acc_dyn_ptp_g",
    "acc_cardiac_band_frac",
    "ppg_acc_spectral_coherence",
    "motion_sqi_score",
]

ACTIVITY_ACC_FEATURES = ["acc_dyn_rms_g", "acc_dyn_ptp_g", "acc_cardiac_band_frac", "acc_mean_x", "acc_mean_y", "acc_mean_z"]
ACTIVITY_MULTIMODAL_FEATURES = ACTIVITY_ACC_FEATURES + [
    "ppg_hr_bpm", "ppg_sdnn_ms", "pSQI", "eda_mean", "eda_std", "temp_mean", "temp_slope",
]


class PPGDaliaActivityAnalyzer:
    """Cohort-isolated activity, motion-quality & ECG-benchmarked analyzer for PPG-DaLiA."""

    COHORT_NAME = "ppg_dalia_activity_and_reliability"
    CLINICAL_SCOPE = "hr_prv_reliability_and_activity_only_no_cvd_labels"

    def __init__(self, adapter: Optional[PPGDaliaAdapter] = None):
        self.adapter = adapter or PPGDaliaAdapter()
        self.extractor = PPGFeatureExtractor(default_fs=64.0)

    def build_feature_table(
        self,
        window_sec: float = 30.0,
        max_subjects: Optional[int] = None,
    ) -> pd.DataFrame:
        """Extract 30s multi-sensor wrist features benchmarked against 700 Hz chest ECG."""
        subjects = self.adapter.list_subjects()
        if max_subjects is not None:
            subjects = subjects[:max_subjects]

        rows: List[Dict[str, Any]] = []
        for sid in subjects:
            rec = self.adapter.load_subject(sid)
            bvp = rec["signals"]["wrist_bvp"]
            acc = rec["signals"]["wrist_acc"]
            eda = rec["signals"]["wrist_eda"]
            temp = rec["signals"]["wrist_temp"]
            act = rec["labels"]["activity_codes"]
            rpeaks = rec["labels"]["rpeaks_ecg_indices"]
            act_map = rec["labels"]["activity_map"]

            fs_bvp = rec["sampling_rates"]["wrist_bvp"]
            fs_acc = rec["sampling_rates"]["wrist_acc"]
            fs_eda = rec["sampling_rates"]["wrist_eda"]
            fs_tmp = rec["sampling_rates"]["wrist_temp"]
            fs_ecg = rec["sampling_rates"]["chest_ecg"]
            fs_act = rec["sampling_rates"]["activity"]

            min_peaks = max(3, int(round(window_sec * 0.4)))
            n_wins = int(rec["duration_sec"] // window_sec)
            for w in range(n_wins):
                ts, te = w * window_sec, (w + 1) * window_sec
                b0, b1 = int(ts * fs_bvp), int(te * fs_bvp)
                a0, a1 = int(ts * fs_acc), int(te * fs_acc)
                d0, d1 = int(ts * fs_eda), int(te * fs_eda)
                t0, t1 = int(ts * fs_tmp), int(te * fs_tmp)
                c0, c1 = int(ts * fs_act), int(te * fs_act)
                e0, e1 = int(ts * fs_ecg), int(te * fs_ecg)

                rp_loc = rpeaks[(rpeaks >= e0) & (rpeaks < e1)] - e0
                if len(rp_loc) < min_peaks:
                    continue

                bvp_win = bvp[b0:b1]
                acc_win = acc[a0:a1]
                clean = clean_ppg_signal(bvp_win, fs=fs_bvp)
                norm = normalize_signal(clean, method="z_score")
                mot_ok, sqi = evaluate_motion_aware_quality(
                    norm, fs=fs_bvp, accel=acc_win, fs_imu=fs_acc, max_motion_rms_g=0.15
                )
                peaks, _ = detect_systolic_peaks(norm, fs=fs_bvp)
                ppg_hrv = extract_hrv_features(peaks, fs=fs_bvp)
                ecg_hrv = extract_hrv_features(rp_loc, fs=fs_ecg)

                act_slice = act[c0:c1]
                acode = int(np.bincount(act_slice).argmax()) if len(act_slice) else 0
                eda_win = eda[d0:d1]
                tmp_win = temp[t0:t1]
                hr_err = abs(ppg_hrv["hr_bpm"] - ecg_hrv["hr_bpm"])
                rmssd_err = abs(ppg_hrv["rmssd_ms"] - ecg_hrv["rmssd_ms"])

                rows.append({
                    "participant_id": rec["participant_id"],
                    "local_subject_id": sid,
                    "window_idx": w,
                    "activity_code": acode,
                    "activity_name": act_map.get(acode, "unknown"),
                    "optical_acceptable": sqi["optical_acceptable"],
                    "motion_aware_acceptable": float(mot_ok),
                    "sSQI": sqi["sSQI"],
                    "kSQI": sqi["kSQI"],
                    "pSQI": sqi["pSQI"],
                    "perfusion_index": sqi["perfusion_index"],
                    "acc_dyn_rms_g": sqi["acc_dyn_rms_g"],
                    "acc_dyn_ptp_g": sqi["acc_dyn_ptp_g"],
                    "acc_cardiac_band_frac": sqi["acc_cardiac_band_frac"],
                    "ppg_acc_spectral_coherence": sqi["ppg_acc_spectral_coherence"],
                    "motion_sqi_score": sqi["motion_sqi_score"],
                    "motion_regime": sqi["motion_regime"],
                    "acc_mean_x": float(np.mean(acc_win[:, 0])) if len(acc_win) else 0.0,
                    "acc_mean_y": float(np.mean(acc_win[:, 1])) if len(acc_win) else 0.0,
                    "acc_mean_z": float(np.mean(acc_win[:, 2])) if len(acc_win) else 0.0,
                    "eda_mean": float(np.mean(eda_win)) if len(eda_win) else np.nan,
                    "eda_std": float(np.std(eda_win)) if len(eda_win) else np.nan,
                    "temp_mean": float(np.mean(tmp_win)) if len(tmp_win) else np.nan,
                    "temp_slope": float(tmp_win[-1] - tmp_win[0]) if len(tmp_win) > 1 else 0.0,
                    "ppg_hr_bpm": ppg_hrv["hr_bpm"],
                    "ppg_sdnn_ms": ppg_hrv["sdnn_ms"],
                    "ppg_rmssd_ms": ppg_hrv["rmssd_ms"],
                    "ecg_hr_bpm": ecg_hrv["hr_bpm"],
                    "ecg_sdnn_ms": ecg_hrv["sdnn_ms"],
                    "ecg_rmssd_ms": ecg_hrv["rmssd_ms"],
                    "hr_abs_err_bpm": round(hr_err, 3),
                    "rmssd_abs_err_ms": round(rmssd_err, 3),
                    "reliable_hr_within_5bpm": int(hr_err <= 5.0),
                })

        return pd.DataFrame(rows)

    def _run_loso_multiclass_activity(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
    ) -> Dict[str, Any]:
        """Leave-One-Subject-Out multiclass activity recognition on steady labeled activities (1-8)."""
        sub = df[df["activity_code"] > 0].copy().reset_index(drop=True)
        if sub["participant_id"].nunique() < 2 or sub["activity_code"].nunique() < 2:
            return {"accuracy": None, "macro_f1": None, "per_subject": pd.DataFrame()}

        X = sub[feature_cols].to_numpy(dtype=np.float64)
        y = sub["activity_code"].to_numpy(dtype=np.int64)
        groups = sub["participant_id"].to_numpy()
        logo = LeaveOneGroupOut()
        oof_pred = np.zeros(len(sub), dtype=np.int64)

        for tr_idx, te_idx in logo.split(X, y, groups=groups):
            imp = SimpleImputer(strategy="median")
            X_tr = imp.fit_transform(X[tr_idx])
            X_te = imp.transform(X[te_idx])
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            clf = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42)
            clf.fit(X_tr_s, y[tr_idx])
            oof_pred[te_idx] = clf.predict(X_te_s)

        sub["oof_pred_act"] = oof_pred
        per_subj = []
        for pid, grp in sub.groupby("participant_id"):
            per_subj.append({
                "participant_id": pid,
                "n_windows": int(len(grp)),
                "accuracy": round(float(accuracy_score(grp["activity_code"], grp["oof_pred_act"])), 4),
                "macro_f1": round(float(f1_score(grp["activity_code"], grp["oof_pred_act"], average="macro", zero_division=0)), 4),
            })

        return {
            "accuracy": round(float(accuracy_score(y, oof_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, oof_pred)), 4),
            "macro_f1": round(float(f1_score(y, oof_pred, average="macro", zero_division=0)), 4),
            "n_windows": int(len(sub)),
            "n_subjects": int(sub["participant_id"].nunique()),
            "per_subject": pd.DataFrame(per_subj),
        }

    def run_experiments(
        self,
        df_features: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Run full LOSO reliability, error regression & activity recognition benchmarks."""
        df = df_features if df_features is not None else self.build_feature_table()
        n_subj = int(df["participant_id"].nunique())

        # 1. Reliability & error curve across ACC intensity bins
        df["acc_bin"] = pd.cut(
            df["acc_dyn_rms_g"],
            bins=[-0.001, 0.03, 0.08, 0.15, 0.25, 10.0],
            labels=["<0.03g_rest", "0.03-0.08g_sedentary", "0.08-0.15g_light", "0.15-0.25g_moderate", ">=0.25g_vigorous"],
        )
        motion_curve = (
            df.groupby("acc_bin", observed=False)
            .agg(
                n=("hr_abs_err_bpm", "count"),
                reliable_5bpm_pct=("reliable_hr_within_5bpm", lambda s: round(100.0 * s.mean(), 1) if len(s) else 0.0),
                hr_mae_bpm=("hr_abs_err_bpm", lambda s: round(float(s.mean()), 2)),
                rmssd_mae_ms=("rmssd_abs_err_ms", lambda s: round(float(s.mean()), 2)),
                psqi_mean=("pSQI", lambda s: round(float(s.mean()), 3)),
            )
            .to_dict(orient="index")
        )

        # 2. LOSO HR Reliability Classification (|HR_err| <= 5 BPM)
        rf_clf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
        rel_experiments = {
            "baseline_majority": run_subject_grouped_classification(
                df, WRIST_OPTICAL_SQI_ONLY, "reliable_hr_within_5bpm", DummyClassifier(strategy="most_frequent"), n_splits=n_subj
            ),
            "optical_sqi_only_rf": run_subject_grouped_classification(
                df, WRIST_OPTICAL_SQI_ONLY, "reliable_hr_within_5bpm", rf_clf, n_splits=n_subj
            ),
            "motion_aware_sqi_rf": run_subject_grouped_classification(
                df, WRIST_MOTION_SQI_FEATURES, "reliable_hr_within_5bpm", rf_clf, n_splits=n_subj
            ),
        }

        # 3. LOSO Continuous HR Error Regression (MAE prediction)
        rf_reg = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
        err_reg_experiments = {
            "mean_baseline": run_subject_grouped_regression(
                df, WRIST_OPTICAL_SQI_ONLY, "hr_abs_err_bpm", DummyRegressor(strategy="mean"), n_splits=n_subj
            ),
            "optical_sqi_only_rf": run_subject_grouped_regression(
                df, WRIST_OPTICAL_SQI_ONLY, "hr_abs_err_bpm", rf_reg, n_splits=n_subj
            ),
            "motion_aware_sqi_rf": run_subject_grouped_regression(
                df, WRIST_MOTION_SQI_FEATURES, "hr_abs_err_bpm", rf_reg, n_splits=n_subj
            ),
        }

        # 4. Activity Classification (ACC only vs Multimodal Wrist)
        act_acc_only = self._run_loso_multiclass_activity(df, ACTIVITY_ACC_FEATURES)
        act_multimodal = self._run_loso_multiclass_activity(df, ACTIVITY_MULTIMODAL_FEATURES)

        # 5. Per-subject summary across all 15 subjects
        subj_rows = []
        for pid, g in df.groupby("participant_id"):
            gated = g[g["motion_aware_acceptable"] == 1.0]
            subj_rows.append({
                "participant_id": pid,
                "n_windows": int(len(g)),
                "mean_acc_rms_g": round(float(g["acc_dyn_rms_g"].mean()), 3),
                "motion_pass_pct": round(float(100.0 * g["motion_aware_acceptable"].mean()), 1),
                "all_hr_mae": round(float(g["hr_abs_err_bpm"].mean()), 2),
                "gated_hr_mae": round(float(gated["hr_abs_err_bpm"].mean()), 2) if len(gated) > 0 else np.nan,
                "reliable_5bpm_pct": round(float(100.0 * g["reliable_hr_within_5bpm"].mean()), 1),
                "all_rmssd_mae": round(float(g["rmssd_abs_err_ms"].mean()), 1),
            })
        per_subj_summary = pd.DataFrame(subj_rows)

        return {
            "cohort_name": self.COHORT_NAME,
            "clinical_scope": self.CLINICAL_SCOPE,
            "n_subjects": n_subj,
            "n_windows": int(len(df)),
            "reliable_hr_class_balance_pct": round(float(100.0 * df["reliable_hr_within_5bpm"].mean()), 1),
            "motion_intensity_curve": motion_curve,
            "reliability_classification_loso": {
                k: {"window_level": v["window_level_metrics"], "subject_level": v["subject_level_metrics"]}
                for k, v in rel_experiments.items()
            },
            "hr_error_regression_loso": {
                k: {"window_level": v["window_level_metrics"], "subject_level": v["subject_level_metrics"]}
                for k, v in err_reg_experiments.items()
            },
            "activity_recognition_loso": {
                "acc_only": {k: v for k, v in act_acc_only.items() if k != "per_subject"},
                "wrist_multimodal_acc_bvp_eda_temp": {k: v for k, v in act_multimodal.items() if k != "per_subject"},
            },
            "per_subject_summary_table": per_subj_summary,
            "per_subject_activity_multimodal": act_multimodal.get("per_subject"),
        }
