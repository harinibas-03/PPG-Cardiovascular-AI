"""
Module 3: LifeSnaps Longitudinal Sleep, Activity, HR, HRV, SpO2 & Stress Analysis
===================================================================================
Independently evaluates free-living longitudinal patterns across 71 LifeSnaps
participants (4+ months) while strictly honoring:
- Missingness & zero-value sentinel masking (`0.0` in rmssd, nremhr, breathing rate)
- Participant wear-adherence quality gating (`min_valid_days`)
- Subject-grouped next-day physiological trajectory baselines (zero leakage)
- Unsupervised behavioral/sleep recovery clustering

Clinical Safety & Scope Notice:
LifeSnaps contains NO clinical CVD diagnosis labels and NO raw optical PPG
waveforms. Lifestyle patterns, sleep phenotypes, and stress fluctuations must
NEVER be presented as cardiovascular disease diagnoses.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from arohan_ppg_cvd.adapters import LifeSnapsAdapter
from arohan_ppg_cvd.cohort_analysis.common import (
    compute_regression_metrics,
    run_subject_grouped_classification,
    run_subject_grouped_regression,
)


NEXT_DAY_HR_FEATURES = [
    "resting_hr",
    "resting_hr_roll_mean_14d",
    "resting_hr_zscore_14d",
    "rmssd",
    "rmssd_roll_mean_14d",
    "sleep_efficiency",
    "sleep_duration_hours",
    "steps",
    "steps_roll_mean_14d",
    "nightly_temperature",
]

STRESS_PRED_FEATURES = [
    "resting_hr",
    "resting_hr_zscore_14d",
    "rmssd",
    "rmssd_zscore_14d",
    "sleep_efficiency",
    "sleep_duration_hours",
    "steps",
    "filteredDemographicVO2Max",
    "nightly_temperature",
]


class LifeSnapsLifestyleAnalyzer:
    """Cohort-isolated longitudinal sleep, HRV, activity & stress pattern analyzer."""

    COHORT_NAME = "lifesnaps_longitudinal_lifestyle"
    SAFETY_NOTICE = (
        "Longitudinal behavioral, sleep, and autonomic wellness analysis only. "
        "LifeSnaps contains NO CVD diagnoses; outputs are NOT clinical diagnoses."
    )

    def __init__(self, adapter: Optional[LifeSnapsAdapter] = None):
        self.adapter = adapter or LifeSnapsAdapter()

    def run_experiments(
        self,
        window_days: int = 14,
        min_valid_days: int = 14,
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Run missingness audit, next-day longitudinal predictions & phenotype clustering."""
        daily_raw, qrep = self.adapter.load_daily_dataframe(clean_sentinels=True)
        adherence_df = self.adapter.get_participant_adherence(min_valid_hr_days=min_valid_days)
        feat_df = self.adapter.build_longitudinal_features(window_days=window_days, min_valid_days=min_valid_days)

        # Restrict longitudinal modeling strictly to participants passing wear-adherence gate
        eligible_df = feat_df[feat_df["quality_gate_passed"]].copy().reset_index(drop=True)

        # Build next-day target pairs strictly within each participant
        pair_frames = []
        for pid, grp in eligible_df.groupby("participant_id", sort=False):
            g = grp.sort_values("date").copy()
            g["date_diff_days"] = g["date"].diff().dt.days
            g["resting_hr_next_day"] = g["resting_hr"].shift(-1)
            g["next_date_gap"] = g["date"].shift(-1) - g["date"]
            g["next_is_consecutive"] = g["next_date_gap"].dt.days == 1
            g["stress_score_next_day"] = g["stress_score"].shift(-1)
            pair_frames.append(g)

        paired_df = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
        hr_next_df = paired_df[
            paired_df["next_is_consecutive"]
            & paired_df["resting_hr"].notna()
            & paired_df["resting_hr_next_day"].notna()
        ].copy().reset_index(drop=True)

        # 1. Next-Day Resting HR Prediction (Persistence vs Ridge vs RF under GroupKFold)
        hr_features = [
            "resting_hr",
            f"resting_hr_roll_mean_{window_days}d",
            f"resting_hr_zscore_{window_days}d",
            "rmssd",
            f"rmssd_roll_mean_{window_days}d",
            "sleep_efficiency",
            "sleep_duration_hours",
            "steps",
            f"steps_roll_mean_{window_days}d",
            "nightly_temperature",
        ]
        stress_features = [
            "resting_hr",
            f"resting_hr_zscore_{window_days}d",
            "rmssd",
            f"rmssd_zscore_{window_days}d",
            "sleep_efficiency",
            "sleep_duration_hours",
            "steps",
            "filteredDemographicVO2Max",
            "nightly_temperature",
        ]

        hr_experiments: Dict[str, Any] = {}
        if len(hr_next_df) >= 10 and hr_next_df["participant_id"].nunique() >= 2:
            persist_metrics = compute_regression_metrics(
                hr_next_df["resting_hr_next_day"].to_numpy(),
                hr_next_df["resting_hr"].to_numpy(),
            )
            hr_experiments["persistence_baseline_today_eq_next"] = {
                "window_level": persist_metrics,
                "n_observations": int(len(hr_next_df)),
                "n_subjects": int(hr_next_df["participant_id"].nunique()),
            }
            for name, reg in [
                ("mean_baseline", DummyRegressor(strategy="mean")),
                ("ridge_longitudinal", Ridge(alpha=10.0)),
                ("rf_longitudinal", RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)),
            ]:
                res = run_subject_grouped_regression(
                    hr_next_df, hr_features, "resting_hr_next_day", reg, n_splits=n_splits
                )
                hr_experiments[name] = {
                    "window_level": res["window_level_metrics"],
                    "subject_level": res["subject_level_metrics"],
                    "n_observations": res["n_windows"],
                    "n_subjects": res["n_subjects"],
                }
            per_subj_rhr = run_subject_grouped_regression(
                hr_next_df,
                hr_features,
                "resting_hr_next_day",
                Ridge(alpha=10.0),
                n_splits=n_splits,
            )["per_subject_predictions"]
        else:
            per_subj_rhr = pd.DataFrame()

        # 2. Next-Day Elevated Stress Detection (stress_score >= median when observed)
        stress_df = paired_df[
            paired_df["next_is_consecutive"] & paired_df["stress_score_next_day"].notna()
        ].copy().reset_index(drop=True)
        stress_experiments: Dict[str, Any] = {}
        if len(stress_df) >= 10 and stress_df["participant_id"].nunique() >= 2:
            median_stress = float(stress_df["stress_score_next_day"].median())
            stress_df["high_stress_next"] = (stress_df["stress_score_next_day"] >= median_stress).astype(int)
            for name, clf in [
                ("baseline_majority", DummyClassifier(strategy="most_frequent")),
                ("rf_stress_predictors", RandomForestClassifier(n_estimators=150, max_depth=6, class_weight="balanced", random_state=42)),
            ]:
                s_res = run_subject_grouped_classification(
                    stress_df, stress_features, "high_stress_next", clf, n_splits=n_splits
                )
                stress_experiments[name] = {
                    "window_level": s_res["window_level_metrics"],
                    "subject_level": s_res["subject_level_metrics"],
                    "n_observations": s_res["n_windows"],
                    "n_subjects": s_res["n_subjects"],
                    "threshold_median": median_stress,
                }

        # 3. Participant-Level Longitudinal Drift & Autonomic Perturbation Summary
        rhr_z_col = f"resting_hr_zscore_{window_days}d"
        rmssd_z_col = f"rmssd_zscore_{window_days}d"
        sleep_z_col = f"sleep_efficiency_zscore_{window_days}d"
        subj_rows = []
        for pid, grp in eligible_df.groupby("participant_id", sort=False):
            g = grp.sort_values("date")
            # Detect days with simultaneous elevated resting HR and suppressed sleep/HRV
            perturb_days = int(
                ((g[rhr_z_col] > 1.5) & (
                    (g[rmssd_z_col] < -1.0) | (g[sleep_z_col] < -1.0)
                )).sum()
            )
            # Linear slope of resting_hr over participant timeline
            valid_rhr = g[g["resting_hr"].notna()]
            if len(valid_rhr) >= 10:
                days_x = (valid_rhr["date"] - valid_rhr["date"].iloc[0]).dt.total_seconds() / 86400.0
                slope_bpm_per_30d = float(np.polyfit(days_x, valid_rhr["resting_hr"], 1)[0] * 30.0)
            else:
                slope_bpm_per_30d = np.nan

            subj_rows.append({
                "participant_id": pid,
                "local_subject_id": g["local_subject_id"].iloc[0],
                "total_days": int(len(g)),
                "valid_rhr_days": int(g["resting_hr"].notna().sum()),
                "valid_rmssd_days": int(g["rmssd"].notna().sum()),
                "valid_spo2_days": int(g["spo2"].notna().sum()),
                "mean_resting_hr": round(float(g["resting_hr"].mean()), 2) if g["resting_hr"].notna().any() else np.nan,
                "std_resting_hr": round(float(g["resting_hr"].std()), 2) if g["resting_hr"].notna().any() else np.nan,
                "rhr_slope_per_30d": round(slope_bpm_per_30d, 3) if np.isfinite(slope_bpm_per_30d) else np.nan,
                "mean_rmssd_ms": round(float(g["rmssd"].mean()), 2) if g["rmssd"].notna().any() else np.nan,
                "mean_sleep_eff": round(float(g["sleep_efficiency"].mean()), 2) if g["sleep_efficiency"].notna().any() else np.nan,
                "mean_steps": round(float(g["steps"].mean()), 1) if g["steps"].notna().any() else np.nan,
                "mean_spo2": round(float(g["spo2"].mean()), 2) if g["spo2"].notna().any() else np.nan,
                "mean_stress_score": round(float(g["stress_score"].mean()), 2) if g["stress_score"].notna().any() else np.nan,
                "autonomic_perturbation_days": perturb_days,
            })
        per_subj_summary = pd.DataFrame(subj_rows)

        # 4. Unsupervised Lifestyle & Recovery Phenotype Clustering across Eligible Participants
        cluster_cols = ["mean_resting_hr", "mean_rmssd_ms", "mean_sleep_eff", "mean_steps"]
        clust_info: Dict[str, Any] = {}
        if len(per_subj_summary) >= 6:
            X_c = SimpleImputer(strategy="median").fit_transform(per_subj_summary[cluster_cols])
            X_c_s = StandardScaler().fit_transform(X_c)
            km = KMeans(n_clusters=3, n_init=20, random_state=42)
            labels = km.fit_predict(X_c_s)
            per_subj_summary["lifestyle_cluster"] = labels
            sil = float(silhouette_score(X_c_s, labels))
            clust_info = {
                "n_participants_clustered": int(len(per_subj_summary)),
                "silhouette_score": round(sil, 4),
                "cluster_profiles": per_subj_summary.groupby("lifestyle_cluster")[cluster_cols + ["autonomic_perturbation_days"]]
                .mean()
                .round(2)
                .to_dict(orient="index"),
            }

        return {
            "cohort_name": self.COHORT_NAME,
            "safety_notice": self.SAFETY_NOTICE,
            "dataset_quality": qrep,
            "adherence_summary": {
                "total_participants": int(len(adherence_df)),
                "eligible_participants_ge_min_days": int(adherence_df["passes_adherence_gate"].sum()),
                "min_valid_hr_days_threshold": min_valid_days,
                "median_hr_adherence_pct": round(float(adherence_df["hr_adherence_pct"].median()), 1),
            },
            "next_day_resting_hr_experiments": hr_experiments,
            "next_day_stress_experiments": stress_experiments,
            "lifestyle_clustering": clust_info,
            "per_subject_longitudinal_table": per_subj_summary,
            "per_subject_rhr_prediction_table": per_subj_rhr,
        }
