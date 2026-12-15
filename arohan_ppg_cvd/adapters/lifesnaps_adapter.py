"""
LifeSnaps Longitudinal Wearable & Behavioral Dataset Adapter
=============================================================
Read-only adapter and quality gate for LifeSnaps (Zenodo Record 7229547, v4).

Dataset Provenance:
- Source: Zenodo (`10.5281/zenodo.7229547`, EU H2020 RAIS project, CC BY 4.0)
- Cohort: 71 free-living participants monitored over 4+ months (2021-04-08 to 2022-01-22)
- Formats:
    * Pre-aggregated CSVs: `daily_fitbit_sema_df_unprocessed.csv` (7,410 rows, 63 cols)
                           `hourly_fitbit_sema_df_unprocessed.csv` (159,508 rows, 39 cols)
    * Validated psychological surveys: `scored_surveys/{breq,panas,personality,stai,ttm}.csv`
    * Raw MongoDB BSON telemetry: `mongo_rais_anonymized/fitbit.bson` (9.23 GiB)
- Data Quality Quirks Handled:
    * Extreme sparsity on optional Fitbit Sense metrics (`scl_avg` ~95% missing,
      `spo2` ~83% missing, `stress_score` ~75% missing, nocturnal HRV/NREMHR ~67% missing).
    * Zero (`0.0`) placeholder sentinels in `rmssd`, `nremhr`, `full_sleep_breathing_rate`.
    * Fitbit baseline-relative sleep stage ratios (`sleep_deep_ratio`, `sleep_rem_ratio` > 1.0).
    * Coarse/mixed demographic encodings (`age`: '<30', '>=30'; `bmi`: '<19', '>=30', numeric).
- Clinical Scope Notice:
    LifeSnaps contains NO clinical CVD diagnosis labels and NO raw optical PPG waveforms.
    Use strictly for longitudinal autonomic/sleep/activity baseline drift modeling.
    Original files on disk are never modified.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from .base import BaseWearableAdapter

logger = logging.getLogger(__name__)

DEFAULT_LIFESNAPS_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "wearable_datasets"
    / "LifeSnaps"
    / "rais_anonymized"
)

ZERO_SENTINEL_COLS = ("rmssd", "nremhr", "full_sleep_breathing_rate")
BASELINE_RELATIVE_SLEEP_COLS = (
    "sleep_deep_ratio",
    "sleep_rem_ratio",
    "sleep_light_ratio",
    "sleep_wake_ratio",
)


class LifeSnapsAdapter(BaseWearableAdapter):
    """Read-only adapter and missingness-aware quality gate for LifeSnaps v4."""

    DATASET_NAME = "lifesnaps"
    LABEL_SCOPE = "longitudinal_sleep_activity_stress_only"

    def __init__(self, data_dir: Optional[Union[str, Path]] = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_LIFESNAPS_DIR
        if (self.data_dir / "rais_anonymized").is_dir():
            self.data_dir = self.data_dir / "rais_anonymized"
        self.csv_dir = self.data_dir / "csv_rais_anonymized"
        self.surveys_dir = self.data_dir / "scored_surveys"

    @staticmethod
    def _parse_bmi_value(val: Any) -> float:
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s.startswith("<"):
            try:
                return float(s[1:]) - 0.5
            except ValueError:
                return np.nan
        if s.startswith(">="):
            try:
                return float(s[2:])
            except ValueError:
                return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan

    def load_daily_dataframe(self, clean_sentinels: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load daily Fitbit + SEMA table with sentinel masking and quality diagnostics."""
        daily_path = self.csv_dir / "daily_fitbit_sema_df_unprocessed.csv"
        if not daily_path.is_file():
            raise FileNotFoundError(f"LifeSnaps daily CSV not found at {daily_path}")

        df = pd.read_csv(daily_path, low_memory=False)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        df["local_subject_id"] = df["id"].astype(str).str.strip()
        df["participant_id"] = self.DATASET_NAME + ":" + df["local_subject_id"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        masked_counts: Dict[str, int] = {}
        if clean_sentinels:
            for col in ZERO_SENTINEL_COLS:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                    zero_mask = df[col] == 0.0
                    n_zero = int(zero_mask.sum())
                    masked_counts[col] = n_zero
                    if n_zero > 0:
                        df.loc[zero_mask, col] = np.nan

        if "bmi" in df.columns:
            df["bmi_raw"] = df["bmi"]
            df["bmi_numeric_approx"] = df["bmi"].apply(self._parse_bmi_value)

        if "age" in df.columns:
            df["age_group"] = df["age"].astype(str).where(df["age"].notna(), other=None)

        if "gender" in df.columns:
            df["gender"] = df["gender"].astype(str).str.upper().where(df["gender"].notna(), other=None)

        # Normalize sleep_duration from milliseconds to hours as a convenience column
        if "sleep_duration" in df.columns:
            df["sleep_duration_hours"] = pd.to_numeric(df["sleep_duration"], errors="coerce") / 3_600_000.0

        df = df.sort_values(["participant_id", "date"]).reset_index(drop=True)

        missing_pct = {
            col: round(float(df[col].isna().mean() * 100.0), 2)
            for col in [
                "bpm", "resting_hr", "nremhr", "rmssd", "spo2",
                "full_sleep_breathing_rate", "stress_score", "scl_avg",
                "sleep_duration", "sleep_efficiency", "steps", "filteredDemographicVO2Max",
            ]
            if col in df.columns
        }

        quality_report = {
            "rows": int(len(df)),
            "n_participants": int(df["participant_id"].nunique()),
            "zero_sentinels_masked": masked_counts,
            "missing_pct": missing_pct,
            "baseline_relative_sleep_columns": list(BASELINE_RELATIVE_SLEEP_COLS),
            "clinical_cvd_label_available": False,
        }
        return df, quality_report

    def load_hourly_dataframe(self) -> pd.DataFrame:
        """Load hourly Fitbit + SEMA table with clean mixed-type handling."""
        hourly_path = self.csv_dir / "hourly_fitbit_sema_df_unprocessed.csv"
        if not hourly_path.is_file():
            raise FileNotFoundError(f"LifeSnaps hourly CSV not found at {hourly_path}")

        df = pd.read_csv(hourly_path, low_memory=False)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        df["local_subject_id"] = df["id"].astype(str).str.strip()
        df["participant_id"] = self.DATASET_NAME + ":" + df["local_subject_id"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df

    def load_scored_surveys(self) -> Dict[str, pd.DataFrame]:
        """Load all validated scored survey CSVs (`breq`, `panas`, `personality`, `stai`, `ttm`)."""
        surveys: Dict[str, pd.DataFrame] = {}
        if not self.surveys_dir.is_dir():
            return surveys
        for p in sorted(self.surveys_dir.glob("*.csv")):
            df = pd.read_csv(p)
            if "Unnamed: 0" in df.columns:
                df = df.drop(columns=["Unnamed: 0"])
            if "user_id" in df.columns:
                df["participant_id"] = self.DATASET_NAME + ":" + df["user_id"].astype(str).str.strip()
            surveys[p.stem] = df
        return surveys

    def get_participant_adherence(self, min_valid_hr_days: int = 14) -> pd.DataFrame:
        """Compute per-participant wear adherence and quality-gate eligibility."""
        daily, _ = self.load_daily_dataframe(clean_sentinels=True)
        rows = []
        for pid, grp in daily.groupby("participant_id"):
            n_days = int(len(grp))
            n_hr = int(grp["resting_hr"].notna().sum()) if "resting_hr" in grp else 0
            n_rmssd = int(grp["rmssd"].notna().sum()) if "rmssd" in grp else 0
            n_sleep = int(grp["sleep_efficiency"].notna().sum()) if "sleep_efficiency" in grp else 0
            n_steps = int(grp["steps"].notna().sum()) if "steps" in grp else 0
            rows.append({
                "participant_id": pid,
                "local_subject_id": grp["local_subject_id"].iloc[0],
                "total_days": n_days,
                "valid_resting_hr_days": n_hr,
                "valid_rmssd_days": n_rmssd,
                "valid_sleep_days": n_sleep,
                "valid_steps_days": n_steps,
                "hr_adherence_pct": round(100.0 * n_hr / max(n_days, 1), 1),
                "passes_adherence_gate": bool(n_hr >= min_valid_hr_days),
            })
        return pd.DataFrame(rows)

    def build_longitudinal_features(
        self,
        window_days: int = 14,
        min_valid_days: int = 7,
    ) -> pd.DataFrame:
        """Extract intra-subject rolling longitudinal autonomic, sleep, and activity features.

        Each feature computes subject-relative z-scores so cross-subject baseline variance
        does not leak across participants. Rows failing ``min_valid_days`` quality gate
        are explicitly marked with ``quality_gate_passed = False``.
        """
        daily, _ = self.load_daily_dataframe(clean_sentinels=True)
        adherence = self.get_participant_adherence(min_valid_hr_days=min_valid_days)
        eligible_map = dict(zip(adherence["participant_id"], adherence["passes_adherence_gate"]))

        out_frames: List[pd.DataFrame] = []
        metric_cols = ["resting_hr", "rmssd", "sleep_efficiency", "steps", "filteredDemographicVO2Max"]
        present_metrics = [c for c in metric_cols if c in daily.columns]

        for pid, grp in daily.groupby("participant_id", sort=False):
            g = grp.sort_values("date").copy()
            for col in present_metrics:
                roll_mean = g[col].rolling(window=window_days, min_periods=max(3, min_valid_days // 2)).mean()
                roll_std = g[col].rolling(window=window_days, min_periods=max(3, min_valid_days // 2)).std()
                g[f"{col}_roll_mean_{window_days}d"] = roll_mean
                g[f"{col}_zscore_{window_days}d"] = np.where(
                    roll_std > 1e-6, (g[col] - roll_mean) / roll_std, np.nan
                )
            g["quality_gate_passed"] = bool(eligible_map.get(pid, False))
            g["label_scope"] = self.LABEL_SCOPE
            g["clinical_cvd_label"] = None
            out_frames.append(g)

        return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()
