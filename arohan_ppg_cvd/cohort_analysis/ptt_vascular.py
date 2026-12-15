"""
Module 2: Pulse Transit Time (PTT) Vascular Timing & Experimental BP Analysis
==============================================================================
Independently explores PAT (ECG R-peak to PPG foot/peak), short-distance finger
PTT (proximal to distal PPG), PPG morphology, load-cell contact pressure, and
IMU motion against pre/post cuff BP measurements in Pulse Transit Time v1.1.0.

Clinical Safety & Scope Notice:
All blood-pressure regressions here are marked strictly as experimental
research estimates. Cross-subject uncalibrated PTT/PAT BP estimation is evaluated
with subject-grouped CV and compared against demographic and mean baselines.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from arohan_ppg_cvd.adapters import PulseTransitTimeAdapter
from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.features.hrv_stats import extract_hrv_features
from arohan_ppg_cvd.preprocessing.sqi import compute_motion_metrics
from arohan_ppg_cvd.cohort_analysis.common import (
    extract_inter_ppg_ptt,
    extract_pat_features,
    run_subject_grouped_regression,
)


PTT_VASCULAR_FEATURES = [
    "pat_ir_foot_ms",
    "pat_ir_peak_ms",
    "pat_ir_foot_std_ms",
    "pat_grn_foot_ms",
    "pat_grn_peak_ms",
    "ptt_ir_prox_dist_ms",
    "ptt_grn_prox_dist_ms",
    "ecg_hr_bpm",
    "ppg_grn_aix",
    "ppg_grn_ri",
    "ppg_grn_pw50_ms",
    "ppg_grn_apg_aging",
    "ppg_grn_psqi",
    "lc1_mean",
    "acc_dyn_rms_g",
]

PTT_DEMOGRAPHIC_FEATURES = ["age", "sex_male", "height_cm", "weight_kg"]


class PTTVascularAnalyzer:
    """Cohort-isolated vascular timing & experimental BP feasibility analyzer."""

    COHORT_NAME = "pulse_transit_time_vascular_research"
    ESTIMATE_PROVENANCE = "experimental_research_estimate_not_clinically_validated"

    def __init__(self, adapter: Optional[PulseTransitTimeAdapter] = None):
        self.adapter = adapter or PulseTransitTimeAdapter()
        self.extractor = PPGFeatureExtractor(default_fs=500.0)

    def build_feature_table(
        self,
        window_sec: float = 30.0,
        max_records: Optional[int] = None,
        resample_uniform: bool = True,
    ) -> pd.DataFrame:
        """Extract synchronized PAT, PTT, PPG morphology, contact force & BP targets."""
        records = self.adapter.list_records()
        if max_records is not None:
            records = records[:max_records]

        rows: List[Dict[str, Any]] = []
        for rid in records:
            rec = self.adapter.load_record(rid, ppg_channel="pleth_1", resample_uniform=resample_uniform)
            if not rec["quality_report"]["acceptable"]:
                continue

            fs = rec["sampling_rate"]
            ppg_ch = rec["ppg_channels"]
            ir_dist = ppg_ch["pleth_1"]
            grn_dist = ppg_ch["pleth_3"]
            ir_prox = ppg_ch["pleth_4"]
            grn_prox = ppg_ch["pleth_6"]
            rpeaks = rec["ecg_rpeak_indices"]
            imu_arr = rec["imu"]
            lc = rec["load_cells"]
            clin = rec["clinical_numerics"]
            demo = rec["demographics"]

            win_samp = int(round(window_sec * fs))
            n_wins = len(ir_dist) // win_samp
            if n_wins == 0:
                continue

            sbp0, sbp1 = clin.get("bp_sys_start"), clin.get("bp_sys_end")
            dbp0, dbp1 = clin.get("bp_dia_start"), clin.get("bp_dia_end")

            min_peaks = max(2, int(round(window_sec * 0.4)))
            for w in range(n_wins):
                i0, i1 = w * win_samp, (w + 1) * win_samp
                rp_loc = rpeaks[(rpeaks >= i0) & (rpeaks < i1)] - i0
                if len(rp_loc) < min_peaks:
                    continue

                grn_feats = self.extractor.extract_from_signal(grn_dist[i0:i1], fs=fs)
                if grn_feats is None:
                    continue

                ecg_hrv = extract_hrv_features(rp_loc, fs=fs)
                pat_ir = extract_pat_features(rp_loc, ir_dist[i0:i1], fs=fs)
                pat_grn = extract_pat_features(rp_loc, grn_dist[i0:i1], fs=fs)
                ptt_ir = extract_inter_ppg_ptt(ir_prox[i0:i1], ir_dist[i0:i1], rp_loc, fs=fs)
                ptt_grn = extract_inter_ppg_ptt(grn_prox[i0:i1], grn_dist[i0:i1], rp_loc, fs=fs)

                mot = compute_motion_metrics(
                    accel=imu_arr[i0:i1, :3], gyro=imu_arr[i0:i1, 3:6], fs_imu=fs, acc_units="auto"
                )
                frac = (w + 0.5) / n_wins
                sbp_interp = (
                    float(sbp0) + frac * (float(sbp1) - float(sbp0))
                    if sbp0 is not None and sbp1 is not None
                    else np.nan
                )
                dbp_interp = (
                    float(dbp0) + frac * (float(dbp1) - float(dbp0))
                    if dbp0 is not None and dbp1 is not None
                    else np.nan
                )

                rows.append({
                    "participant_id": rec["participant_id"],
                    "local_subject_id": rec["local_subject_id"],
                    "record_id": rid,
                    "activity": rec["activity"],
                    "window_idx": w,
                    "estimate_provenance": self.ESTIMATE_PROVENANCE,
                    "age": demo.get("age"),
                    "sex_male": 1.0 if str(demo.get("gender", "")).lower() == "male" else 0.0,
                    "height_cm": demo.get("height_cm"),
                    "weight_kg": demo.get("weight_kg"),
                    "bp_sys_start": sbp0,
                    "bp_sys_end": sbp1,
                    "bp_dia_start": dbp0,
                    "bp_dia_end": dbp1,
                    "bp_sys_interp": round(sbp_interp, 2) if np.isfinite(sbp_interp) else np.nan,
                    "bp_dia_interp": round(dbp_interp, 2) if np.isfinite(dbp_interp) else np.nan,
                    "spo2_start": clin.get("spo2_start"),
                    "spo2_end": clin.get("spo2_end"),
                    "pat_ir_foot_ms": pat_ir["pat_foot_mean_ms"],
                    "pat_ir_peak_ms": pat_ir["pat_peak_mean_ms"],
                    "pat_ir_foot_std_ms": pat_ir["pat_foot_std_ms"],
                    "pat_grn_foot_ms": pat_grn["pat_foot_mean_ms"],
                    "pat_grn_peak_ms": pat_grn["pat_peak_mean_ms"],
                    "ptt_ir_prox_dist_ms": ptt_ir["ptt_foot_mean_ms"],
                    "ptt_grn_prox_dist_ms": ptt_grn["ptt_foot_mean_ms"],
                    "ecg_hr_bpm": ecg_hrv["hr_bpm"],
                    "ppg_grn_aix": grn_feats.get("mean_augmentation_index"),
                    "ppg_grn_ri": grn_feats.get("mean_reflection_index"),
                    "ppg_grn_pw50_ms": grn_feats.get("mean_pw50"),
                    "ppg_grn_apg_aging": grn_feats.get("mean_apg_aging_index"),
                    "ppg_grn_psqi": grn_feats.get("pSQI"),
                    "lc1_mean": float(np.mean(lc[i0:i1, 0])),
                    "lc2_mean": float(np.mean(lc[i0:i1, 1])),
                    "acc_dyn_rms_g": mot["acc_dyn_rms_g"],
                    "gyro_rms_dps": mot["gyro_rms_dps"],
                })

        return pd.DataFrame(rows)

    def run_experiments(
        self,
        df_features: Optional[pd.DataFrame] = None,
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate PAT/PTT vascular relationships & experimental cross-subject BP models."""
        df = df_features if df_features is not None else self.build_feature_table()
        sit_df = df[df["activity"] == "sit"].copy().reset_index(drop=True)

        mean_reg = DummyRegressor(strategy="mean")
        ridge_reg = Ridge(alpha=10.0)
        rf_reg = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42)

        bp_results: Dict[str, Any] = {}
        for subset_name, sub_df in [("sit_only", sit_df), ("all_activities", df)]:
            for target_col in ["bp_sys_interp", "bp_dia_interp"]:
                key_prefix = f"{subset_name}_{target_col}"
                bp_results[f"{key_prefix}_mean_baseline"] = run_subject_grouped_regression(
                    sub_df, PTT_VASCULAR_FEATURES, target_col, mean_reg, n_splits=n_splits
                )
                bp_results[f"{key_prefix}_demographics_ridge"] = run_subject_grouped_regression(
                    sub_df, PTT_DEMOGRAPHIC_FEATURES, target_col, ridge_reg, n_splits=n_splits
                )
                bp_results[f"{key_prefix}_vascular_ridge"] = run_subject_grouped_regression(
                    sub_df, PTT_VASCULAR_FEATURES, target_col, ridge_reg, n_splits=n_splits
                )
                bp_results[f"{key_prefix}_vascular_rf"] = run_subject_grouped_regression(
                    sub_df, PTT_VASCULAR_FEATURES, target_col, rf_reg, n_splits=n_splits
                )

        # Correlations: PAT/PTT/lc1 vs BP during rest & across activities
        corr_cols = [
            "pat_ir_foot_ms", "pat_grn_foot_ms", "ptt_ir_prox_dist_ms",
            "ptt_grn_prox_dist_ms", "ppg_grn_apg_aging", "lc1_mean", "acc_dyn_rms_g",
            "bp_sys_interp", "bp_dia_interp",
        ]
        sit_corr = sit_df[corr_cols].corr().round(3)[["bp_sys_interp", "bp_dia_interp", "lc1_mean"]].to_dict()
        act_summary = (
            df.groupby("activity")[
                ["pat_ir_foot_ms", "pat_grn_foot_ms", "ptt_ir_prox_dist_ms", "ecg_hr_bpm", "bp_sys_interp", "bp_dia_interp", "lc1_mean", "acc_dyn_rms_g"]
            ]
            .median(numeric_only=True)
            .round(2)
            .to_dict(orient="index")
        )

        # Within-subject BP shift (post - pre) vs PAT shift (end window - start window)
        within_rows = []
        for rid, grp in df.groupby("record_id"):
            if len(grp) < 2:
                continue
            g = grp.sort_values("window_idx")
            within_rows.append({
                "record_id": rid,
                "participant_id": g["participant_id"].iloc[0],
                "activity": g["activity"].iloc[0],
                "delta_sbp": float(g["bp_sys_end"].iloc[0] - g["bp_sys_start"].iloc[0]),
                "delta_pat_grn_ms": float(g["pat_grn_foot_ms"].iloc[-1] - g["pat_grn_foot_ms"].iloc[0]),
            })
        within_df = pd.DataFrame(within_rows).dropna()
        if len(within_df) >= 5 and within_df["delta_pat_grn_ms"].std() > 1e-6:
            r_w, p_w = stats.pearsonr(within_df["delta_sbp"], within_df["delta_pat_grn_ms"])
        else:
            r_w, p_w = 0.0, 1.0

        return {
            "cohort_name": self.COHORT_NAME,
            "estimate_provenance": self.ESTIMATE_PROVENANCE,
            "n_subjects": int(df["participant_id"].nunique()),
            "n_records": int(df["record_id"].nunique()),
            "n_windows": int(len(df)),
            "bp_experiments": {
                k: {
                    "window_level": v["window_level_metrics"],
                    "subject_level": v["subject_level_metrics"],
                    "n_subjects": v["n_subjects"],
                    "n_windows": v["n_windows"],
                }
                for k, v in bp_results.items()
            },
            "per_subject_sit_sbp_rf": bp_results["sit_only_bp_sys_interp_vascular_rf"]["per_subject_predictions"],
            "sit_correlations": sit_corr,
            "activity_medians": act_summary,
            "within_record_delta_sbp_vs_delta_pat_corr": {
                "n_records": int(len(within_df)),
                "pearson_r": round(float(r_w), 4),
                "p_value": round(float(p_w), 5),
            },
        }
