"""
Module 1: Auricle Heart Failure vs. Healthy Multimodal Analysis
================================================================
Independently evaluates multimodal physiological differences (Finger/Ear PPG,
ECG, Seismocardiography IMU, Respiration, and Pulse Arrival Time) between
Healthy Controls (HC, n=42) and Heart Failure Cohort (HFC, n=28) in Auricle.

Key Validation Controls:
- Strictly subject-grouped StratifiedGroupKFold (zero session/window leakage).
- Explicit confounding controls: compares Demographics-Only (Age+Sex),
  PPG-Only, Multimodal Physiology, Age/Sex-Residualized features, and
  an Overlapping-Age Subgroup (21-57 yrs).
- Reports class balance, per-subject out-of-fold results, and clinical metadata
  (NYHA, LVEF, AFib) without claiming diagnostic capability.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from arohan_ppg_cvd.adapters import AuricleAdapter
from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.features.hrv_stats import extract_hrv_features
from arohan_ppg_cvd.preprocessing.sqi import compute_motion_metrics
from arohan_ppg_cvd.cohort_analysis.common import (
    detect_ecg_rpeaks,
    extract_pat_features,
    run_subject_grouped_classification,
)


AURICLE_PPG_FEATURES = [
    "ppg_finger_hr_bpm",
    "ppg_finger_rmssd_ms",
    "ppg_finger_sdnn_ms",
    "ppg_finger_aix",
    "ppg_finger_ri",
    "ppg_finger_pw50_ms",
    "ppg_finger_crest_ms",
    "ppg_finger_apg_aging",
    "ppg_finger_ssqi",
    "ppg_finger_ksqi",
    "ppg_finger_psqi",
    "ppg_ear_hr_bpm",
    "ppg_ear_psqi",
    "ppg_ear_apg_aging",
]

AURICLE_MULTIMODAL_FEATURES = AURICLE_PPG_FEATURES + [
    "ecg_hr_bpm",
    "ecg_rmssd_ms",
    "ecg_sdnn_ms",
    "pat_finger_foot_ms",
    "pat_finger_peak_ms",
    "pat_finger_foot_std_ms",
    "pat_ear_foot_ms",
    "ear_to_finger_pat_diff_ms",
    "scg_dyn_rms",
    "scg_cardiac_band_frac",
    "resp_rate_bpm",
    "resp_std",
]

AURICLE_DEMOGRAPHIC_FEATURES = ["age", "sex_male", "height_cm", "weight_kg"]


class AuricleHeartFailureAnalyzer:
    """Cohort-isolated multimodal HF vs. Healthy analyzer for Auricle v1.0.0."""

    COHORT_NAME = "auricle_heart_failure_research"
    CLINICAL_DISCLAIMER = (
        "Research-only cohort analysis on PhysioNet Auricle (N=70). Not a validated "
        "clinical heart-failure diagnostic tool; HC vs HFC has substantial age confounding."
    )

    def __init__(self, adapter: Optional[AuricleAdapter] = None):
        self.adapter = adapter or AuricleAdapter()
        self.extractor = PPGFeatureExtractor(default_fs=1000.0)

    def _extract_respiration_features(self, resp: np.ndarray, fs: float) -> Dict[str, float]:
        arr = np.asarray(resp, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size < int(fs * 10.0) or np.std(arr) < 1e-8:
            return {"resp_rate_bpm": np.nan, "resp_std": 0.0}
        arr_det = sp_signal.detrend(arr)
        freqs, psd = sp_signal.welch(arr_det, fs=fs, nperseg=min(arr_det.size, int(fs * 20.0)))
        mask = (freqs >= 0.08) & (freqs <= 0.60)  # 4.8 - 36 breaths/min
        if not np.any(mask):
            return {"resp_rate_bpm": np.nan, "resp_std": float(np.std(arr_det))}
        dom_f = float(freqs[mask][np.argmax(psd[mask])])
        return {
            "resp_rate_bpm": round(dom_f * 60.0, 2),
            "resp_std": round(float(np.std(arr_det)), 4),
        }

    def _extract_window_row(
        self,
        sess_data: Dict[str, Any],
        window_idx: int,
        start_sec: float,
    ) -> Optional[Dict[str, Any]]:
        sigs = sess_data["signals"]
        fs = sess_data["sampling_rate"]
        ppg_f = sigs.get("PPG_Finger")
        ecg = sigs.get("ECG")
        if ppg_f is None or ecg is None or not sess_data["quality_report"]["acceptable"]:
            return None

        # Clean NaNs if any WFDB sentinel existed
        if np.isnan(ppg_f).mean() > 0.1 or np.isnan(ecg).mean() > 0.1:
            return None
        ppg_f_clean = pd.Series(ppg_f).interpolate().bfill().ffill().to_numpy(dtype=np.float32)
        ecg_clean = pd.Series(ecg).interpolate().bfill().ffill().to_numpy(dtype=np.float32)

        f_feats = self.extractor.extract_from_signal(ppg_f_clean, fs=fs)
        if f_feats is None:
            return None

        # Ear PPG
        ppg_e = sigs.get("PPG_Ear")
        e_feats = None
        if ppg_e is not None and np.isnan(ppg_e).mean() <= 0.1:
            ppg_e_clean = pd.Series(ppg_e).interpolate().bfill().ffill().to_numpy(dtype=np.float32)
            e_feats = self.extractor.extract_from_signal(ppg_e_clean, fs=fs)
        else:
            ppg_e_clean = None

        # ECG + PAT
        rpeaks = detect_ecg_rpeaks(ecg_clean, fs=fs)
        ecg_hrv = extract_hrv_features(rpeaks, fs=fs)
        pat_f = extract_pat_features(rpeaks, ppg_f_clean, fs=fs)
        pat_e = (
            extract_pat_features(rpeaks, ppg_e_clean, fs=fs)
            if ppg_e_clean is not None
            else {"pat_foot_mean_ms": np.nan}
        )

        # SCG / IMU
        if all(k in sigs for k in ("Accelerometer_X", "Accelerometer_Y", "Accelerometer_Z")):
            acc = np.column_stack([sigs["Accelerometer_X"], sigs["Accelerometer_Y"], sigs["Accelerometer_Z"]])
            scg_info = compute_motion_metrics(accel=acc, fs_imu=fs, acc_units="g")
        else:
            scg_info = {"acc_dyn_rms_g": np.nan, "acc_cardiac_band_frac": np.nan}

        # Respiration
        resp_info = (
            self._extract_respiration_features(sigs["Respiration_Belt"], fs=fs)
            if "Respiration_Belt" in sigs
            else {"resp_rate_bpm": np.nan, "resp_std": np.nan}
        )

        # Reference CNAP hemodynamics (strictly excluded from predictor inputs)
        def _valid_med(cname: str) -> float:
            arr = sigs.get(cname)
            if arr is None:
                return np.nan
            v = arr[np.isfinite(arr) & (arr > 0.0)]
            return round(float(np.median(v)), 2) if v.size > 0 else np.nan

        demo = sess_data.get("demographics", {})
        pat_f_ms = pat_f.get("pat_foot_mean_ms", np.nan)
        pat_e_ms = pat_e.get("pat_foot_mean_ms", np.nan)
        ear_finger_diff = (
            round(float(pat_f_ms - pat_e_ms), 2)
            if np.isfinite(pat_f_ms) and np.isfinite(pat_e_ms)
            else np.nan
        )

        return {
            "participant_id": sess_data["participant_id"],
            "local_subject_id": sess_data["local_subject_id"],
            "session_id": sess_data["session_id"],
            "window_idx": window_idx,
            "start_sec": round(start_sec, 1),
            "cohort": sess_data["cohort"],
            "clinical_hf_label": sess_data["clinical_hf_label"],
            "age": demo.get("Age"),
            "sex_male": 1.0 if str(demo.get("Gender", "")).lower() == "male" else 0.0,
            "height_cm": demo.get("Height (cm)"),
            "weight_kg": demo.get("Weight (kg)"),
            "lvef_pct": demo.get("lvef_pct"),
            "nyha_class_num": demo.get("nyha_class_num"),
            "prev_afib": demo.get("Previous Atrial Fibrillation"),
            "ppg_finger_hr_bpm": f_feats.get("hr_bpm"),
            "ppg_finger_rmssd_ms": f_feats.get("rmssd_ms"),
            "ppg_finger_sdnn_ms": f_feats.get("sdnn_ms"),
            "ppg_finger_aix": f_feats.get("mean_augmentation_index"),
            "ppg_finger_ri": f_feats.get("mean_reflection_index"),
            "ppg_finger_pw50_ms": f_feats.get("mean_pw50"),
            "ppg_finger_crest_ms": f_feats.get("mean_crest_time_ratio"),
            "ppg_finger_apg_aging": f_feats.get("mean_apg_aging_index"),
            "ppg_finger_ssqi": f_feats.get("sSQI"),
            "ppg_finger_ksqi": f_feats.get("kSQI"),
            "ppg_finger_psqi": f_feats.get("pSQI"),
            "ppg_ear_hr_bpm": e_feats.get("hr_bpm") if e_feats else np.nan,
            "ppg_ear_psqi": e_feats.get("pSQI") if e_feats else np.nan,
            "ppg_ear_apg_aging": e_feats.get("mean_apg_aging_index") if e_feats else np.nan,
            "ecg_hr_bpm": ecg_hrv.get("hr_bpm"),
            "ecg_rmssd_ms": ecg_hrv.get("rmssd_ms"),
            "ecg_sdnn_ms": ecg_hrv.get("sdnn_ms"),
            "pat_finger_foot_ms": pat_f_ms,
            "pat_finger_peak_ms": pat_f.get("pat_peak_mean_ms"),
            "pat_finger_foot_std_ms": pat_f.get("pat_foot_std_ms"),
            "pat_ear_foot_ms": pat_e_ms,
            "ear_to_finger_pat_diff_ms": ear_finger_diff,
            "scg_dyn_rms": scg_info.get("acc_dyn_rms_g"),
            "scg_cardiac_band_frac": scg_info.get("acc_cardiac_band_frac"),
            "resp_rate_bpm": resp_info.get("resp_rate_bpm"),
            "resp_std": resp_info.get("resp_std"),
            "ref_cardiac_output": _valid_med("Cardiac_Output"),
            "ref_stroke_volume": _valid_med("Stroke_Volume"),
            "ref_svr": _valid_med("SVR"),
            "ref_sbp": _valid_med("Systolic_BP"),
            "ref_dbp": _valid_med("Diastolic_BP"),
        }

    def build_feature_table(
        self,
        windows_per_session: int = 8,
        window_sec: float = 30.0,
        max_sessions: Optional[int] = None,
    ) -> pd.DataFrame:
        """Extract evenly-spaced bounded multimodal windows across Auricle sessions."""
        sessions = self.adapter.list_sessions()
        if max_sessions is not None:
            sessions = sessions[:max_sessions]

        rows: List[Dict[str, Any]] = []
        for s_rel in sessions:
            # Read header metadata quickly via initial slice to get total duration
            probe = self.adapter.load_session(s_rel, channels=["PPG_Finger", "ECG"], start_sec=0.0, duration_sec=2.0)
            tot_dur = probe["total_duration_sec"]
            usable = max(0.0, tot_dur - window_sec)
            if usable <= 0.0:
                starts = [0.0]
            elif windows_per_session <= 1:
                starts = [min(60.0, usable)]
            else:
                starts = np.linspace(30.0 if usable > 60.0 else 0.0, usable, windows_per_session).tolist()

            for w_idx, t0 in enumerate(starts):
                sess = self.adapter.load_session(s_rel, start_sec=float(t0), duration_sec=window_sec)
                row = self._extract_window_row(sess, w_idx, float(t0))
                if row is not None:
                    rows.append(row)

        return pd.DataFrame(rows)

    def run_experiments(
        self,
        df_features: Optional[pd.DataFrame] = None,
        windows_per_session: int = 8,
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Run full subject-grouped classification suite + age/sex confounding controls."""
        df = df_features if df_features is not None else self.build_feature_table(windows_per_session=windows_per_session)
        df = df[df["clinical_hf_label"].isin([0, 1])].copy().reset_index(drop=True)

        subj_demo = df.drop_duplicates("participant_id")
        cohort_balance = {
            "n_windows": int(len(df)),
            "n_subjects": int(len(subj_demo)),
            "hc_subjects": int((subj_demo["clinical_hf_label"] == 0).sum()),
            "hfc_subjects": int((subj_demo["clinical_hf_label"] == 1).sum()),
            "hc_mean_age": round(float(subj_demo.loc[subj_demo["clinical_hf_label"] == 0, "age"].mean()), 1),
            "hfc_mean_age": round(float(subj_demo.loc[subj_demo["clinical_hf_label"] == 1, "age"].mean()), 1),
        }

        rf_model = RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        )
        lr_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

        experiments: Dict[str, Any] = {}
        experiments["baseline_majority"] = run_subject_grouped_classification(
            df, AURICLE_PPG_FEATURES, "clinical_hf_label",
            DummyClassifier(strategy="most_frequent"), n_splits=n_splits
        )
        experiments["confounder_demographics_only"] = run_subject_grouped_classification(
            df, AURICLE_DEMOGRAPHIC_FEATURES, "clinical_hf_label",
            lr_model, n_splits=n_splits
        )
        experiments["ppg_only_noninvasive"] = run_subject_grouped_classification(
            df, AURICLE_PPG_FEATURES, "clinical_hf_label",
            rf_model, n_splits=n_splits
        )
        experiments["multimodal_physiology_rf"] = run_subject_grouped_classification(
            df, AURICLE_MULTIMODAL_FEATURES, "clinical_hf_label",
            rf_model, n_splits=n_splits
        )
        experiments["multimodal_physiology_age_sex_residualized"] = run_subject_grouped_classification(
            df, AURICLE_MULTIMODAL_FEATURES, "clinical_hf_label",
            rf_model, n_splits=n_splits, residualize_cols=["age", "sex_male"]
        )

        # Overlapping age subgroup (21-57 years) to control for extreme age separation
        df_matched = df[(df["age"] >= 21.0) & (df["age"] <= 57.0)].copy().reset_index(drop=True)
        matched_subj = df_matched.drop_duplicates("participant_id")
        matched_balance = {
            "n_windows": int(len(df_matched)),
            "n_subjects": int(len(matched_subj)),
            "hc_subjects": int((matched_subj["clinical_hf_label"] == 0).sum()),
            "hfc_subjects": int((matched_subj["clinical_hf_label"] == 1).sum()),
            "hc_mean_age": round(float(matched_subj.loc[matched_subj["clinical_hf_label"] == 0, "age"].mean()), 1) if len(matched_subj) else None,
            "hfc_mean_age": round(float(matched_subj.loc[matched_subj["clinical_hf_label"] == 1, "age"].mean()), 1) if len(matched_subj) else None,
        }
        if matched_subj["clinical_hf_label"].nunique() == 2 and len(matched_subj) >= 6:
            experiments["age_matched_demographics_only"] = run_subject_grouped_classification(
                df_matched, AURICLE_DEMOGRAPHIC_FEATURES, "clinical_hf_label",
                lr_model, n_splits=min(n_splits, int(matched_subj["clinical_hf_label"].value_counts().min()))
            )
            experiments["age_matched_multimodal_rf"] = run_subject_grouped_classification(
                df_matched, AURICLE_MULTIMODAL_FEATURES, "clinical_hf_label",
                rf_model, n_splits=min(n_splits, int(matched_subj["clinical_hf_label"].value_counts().min()))
            )

        # Attach clinical context onto per-subject multimodal table
        subj_meta = df.drop_duplicates("participant_id")[
            ["participant_id", "local_subject_id", "age", "sex_male", "lvef_pct", "nyha_class_num", "prev_afib", "ref_cardiac_output", "ref_sbp"]
        ]
        per_subj = experiments["multimodal_physiology_rf"]["per_subject_predictions"].merge(
            subj_meta, on="participant_id", how="left"
        )

        # Summarize physiological modality differences (HC vs HFC)
        phys_summary = (
            df.groupby("cohort")[AURICLE_MULTIMODAL_FEATURES + ["ref_cardiac_output", "ref_stroke_volume", "ref_svr", "ref_sbp"]]
            .median(numeric_only=True)
            .round(3)
            .to_dict(orient="index")
        )

        return {
            "cohort_name": self.COHORT_NAME,
            "disclaimer": self.CLINICAL_DISCLAIMER,
            "cohort_balance": cohort_balance,
            "age_matched_balance": matched_balance,
            "experiments": {
                k: {
                    "window_level": v["window_level_metrics"],
                    "subject_level": v["subject_level_metrics"],
                    "n_subjects": v["n_subjects"],
                    "n_windows": v["n_windows"],
                }
                for k, v in experiments.items()
            },
            "per_subject_multimodal_table": per_subj,
            "physiological_medians_by_cohort": phys_summary,
        }
