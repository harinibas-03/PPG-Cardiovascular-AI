"""
Pulse Transit Time (PTT) PPG Dataset Adapter
============================================
Read-only adapter and quality gate for the PhysioNet/AWS Pulse Transit Time PPG
Dataset (v1.1.0, Mehrgardt et al., University of Sydney).

Dataset Provenance:
- Source: PhysioNet / AWS Open Data Registry (`pulse-transit-time-ppg/1.1.0`)
- Cohort: 22 healthy subjects (`s1`-`s22`), 66 recordings across `sit`, `walk`, `run`
- Signals (500 Hz synchronized):
    * 3-lead `ecg` + annotated ECG R-peaks (`peaks`)
    * 6 unfiltered optical PPG channels from 2x MAX30101 sensors:
      - Distal index finger: `pleth_1` (IR 880nm), `pleth_2` (Red 660nm), `pleth_3` (Green 537nm)
      - Proximal base of finger: `pleth_4` (IR), `pleth_5` (Red), `pleth_6` (Green)
    * 2 contact pressure load cells (`lc_1`, `lc_2`; native 80 Hz)
    * 3 temperatures (`temp_1`, `temp_2` native 10 Hz; `temp_3` 500 Hz)
    * 6-axis IMU: accel (`a_x`, `a_y`, `a_z`) + gyro (`g_x`, `g_y`, `g_z`)
- Reference Clinical Numerics (`subjects_info.csv`):
    Start/end systolic & diastolic cuff BP (OMRON HEM-7322), HR, and SpO2.
- Clinical Scope Notice:
    No clinical CVD disease diagnoses exist in this dataset. Original files are unchanged.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging
import numpy as np
import pandas as pd
from .base import BaseWearableAdapter

logger = logging.getLogger(__name__)

DEFAULT_PTT_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "wearable_datasets"
    / "PulseTransitTime"
)

PPG_CHANNEL_WAVELENGTHS: Dict[str, str] = {
    "pleth_1": "distal_ir_880nm",
    "pleth_2": "distal_red_660nm",
    "pleth_3": "distal_green_537nm",
    "pleth_4": "proximal_ir_880nm",
    "pleth_5": "proximal_red_660nm",
    "pleth_6": "proximal_green_537nm",
}

ALL_PPG_CHANNELS = tuple(PPG_CHANNEL_WAVELENGTHS.keys())


class PulseTransitTimeAdapter(BaseWearableAdapter):
    """Read-only adapter for Pulse Transit Time PPG v1.1.0 CSV + WFDB metadata."""

    DATASET_NAME = "pulse_transit_time"
    LABEL_SCOPE = "bp_spo2_hr_and_activity_only"
    NOMINAL_FS = 500.0

    def __init__(self, data_dir: Optional[Union[str, Path]] = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_PTT_DIR
        self.csv_dir = self.data_dir / "csv"

    def load_subjects_info(self) -> pd.DataFrame:
        """Load and clean `subjects_info.csv` without altering the source file."""
        info_path = self.csv_dir / "subjects_info.csv"
        if not info_path.is_file():
            raise FileNotFoundError(f"subjects_info.csv not found at {info_path}")
        df = pd.read_csv(info_path)
        df["local_subject_id"] = df["record"].astype(str).str.extract(r"^(s\d+)_")[0]
        df["participant_id"] = self.DATASET_NAME + ":" + df["local_subject_id"].astype(str)
        df["gender"] = df["gender"].astype(str).str.strip().str.lower()
        return df

    def list_records(self) -> List[str]:
        """Return sorted recording identifiers (e.g. ['s10_run', ...])."""
        rec_file = self.data_dir / "RECORDS"
        if rec_file.is_file():
            return sorted(l.strip() for l in rec_file.read_text(encoding="utf-8").splitlines() if l.strip())
        if not self.csv_dir.is_dir():
            return []
        return sorted(
            p.stem for p in self.csv_dir.glob("*.csv") if p.name != "subjects_info.csv"
        )

    def _read_hea_summary(self, record_id: str) -> Optional[Dict[str, Any]]:
        hea_path = self.data_dir / f"{record_id}.hea"
        if not hea_path.is_file():
            return None
        lines = [l.strip() for l in hea_path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        if not lines:
            return None
        parts = lines[0].split()
        return {
            "n_signals": int(parts[1]),
            "fs": float(parts[2]),
            "n_samples": int(parts[3]),
        }

    def load_record(
        self,
        record_id: str,
        ppg_channel: str = "pleth_1",
        resample_uniform: bool = False,
    ) -> Dict[str, Any]:
        """Load one PulseTransitTime session with timestamp-jitter verification.

        Parameters
        ----------
        record_id : str
            Recording stem such as ``'s10_sit'``.
        ppg_channel : str
            Primary PPG channel (``'pleth_1'``..``'pleth_6'`` or ``'all'``).
        resample_uniform : bool
            If True, interpolates waveform channels onto a strict uniform 500 Hz grid
            to eliminate minor timestamp jitter/gaps (observed max gap up to ~50 ms).
        """
        if ppg_channel != "all" and ppg_channel not in ALL_PPG_CHANNELS:
            raise ValueError(f"Unsupported ppg_channel '{ppg_channel}'. Choose from {ALL_PPG_CHANNELS} or 'all'.")

        csv_path = self.csv_dir / f"{record_id}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"PTT recording CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        hea_meta = self._read_hea_summary(record_id)
        fs = hea_meta["fs"] if hea_meta else self.NOMINAL_FS

        # Parse timestamps into relative elapsed seconds cleanly
        t_parsed = pd.to_datetime(df["time"], format="ISO8601")
        rel_time = (t_parsed - t_parsed.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
        dt_ms = np.diff(rel_time) * 1000.0 if len(rel_time) > 1 else np.array([2.0])
        dt_med_ms = float(np.median(dt_ms))
        dt_max_ms = float(np.max(dt_ms))
        jitter_count = int(np.sum(np.abs(dt_ms - (1000.0 / fs)) > 1.0))

        # Subject & clinical numerics metadata
        local_subj = record_id.split("_")[0]
        subj_row: Dict[str, Any] = {}
        info_path = self.csv_dir / "subjects_info.csv"
        if info_path.is_file():
            info_df = self.load_subjects_info()
            matched = info_df[info_df["record"] == record_id]
            if not matched.empty:
                subj_row = matched.iloc[0].to_dict()

        nan_count = int(df.drop(columns=["time"]).isna().sum().sum())
        signal_cols = [c for c in df.columns if c != "time"]

        # Optional uniform grid resampling for sub-ms PTT analysis
        if resample_uniform and len(rel_time) > 2:
            n_unif = max(2, int(round(rel_time[-1] * fs)) + 1)
            t_grid = np.linspace(0.0, (n_unif - 1) / fs, n_unif, dtype=np.float64)
            resampled: Dict[str, np.ndarray] = {}
            for col in signal_cols:
                if col == "peaks":
                    peak_times = rel_time[df["peaks"].to_numpy() == 1]
                    new_peaks = np.zeros(n_unif, dtype=np.int32)
                    if peak_times.size > 0:
                        idx = np.clip(np.round(peak_times * fs).astype(int), 0, n_unif - 1)
                        new_peaks[idx] = 1
                    resampled[col] = new_peaks
                else:
                    vals = pd.to_numeric(df[col], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=np.float64)
                    resampled[col] = np.interp(t_grid, rel_time, vals).astype(np.float32)
            rel_time = t_grid
            chan_arrays = resampled
        else:
            chan_arrays = {
                col: (
                    df[col].to_numpy(dtype=np.int32)
                    if col == "peaks"
                    else pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
                )
                for col in signal_cols
            }

        primary_sig = (
            np.column_stack([chan_arrays[c] for c in ALL_PPG_CHANNELS]).astype(np.float32)
            if ppg_channel == "all"
            else chan_arrays[ppg_channel].astype(np.float32)
        )

        flatlines = [
            c
            for c in ALL_PPG_CHANNELS
            if c in chan_arrays and float(np.nanstd(chan_arrays[c])) < 1e-8
        ]
        hea_row_match = (hea_meta is None) or (len(df) == hea_meta["n_samples"])

        return {
            "dataset": self.DATASET_NAME,
            "label_scope": self.LABEL_SCOPE,
            "participant_id": f"{self.DATASET_NAME}:{local_subj}",
            "local_subject_id": local_subj,
            "record_id": record_id,
            "activity": subj_row.get("activity") or (record_id.split("_")[1] if "_" in record_id else None),
            "sampling_rate": float(fs),
            "duration_sec": round(float(len(rel_time) / fs), 3),
            "time_sec": rel_time,
            "signal": primary_sig,
            "ppg_channels": {c: chan_arrays[c] for c in ALL_PPG_CHANNELS if c in chan_arrays},
            "ppg_wavelengths": PPG_CHANNEL_WAVELENGTHS,
            "ecg": chan_arrays.get("ecg"),
            "ecg_peaks_mask": chan_arrays.get("peaks"),
            "ecg_rpeak_indices": np.where(chan_arrays.get("peaks", np.array([])) == 1)[0],
            "imu": np.column_stack([chan_arrays[c] for c in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]])
            if all(c in chan_arrays for c in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"])
            else None,
            "load_cells": np.column_stack([chan_arrays["lc_1"], chan_arrays["lc_2"]])
            if "lc_1" in chan_arrays and "lc_2" in chan_arrays
            else None,
            "temperatures": {c: chan_arrays[c] for c in ["temp_1", "temp_2", "temp_3"] if c in chan_arrays},
            "clinical_numerics": {
                "bp_sys_start": subj_row.get("bp_sys_start"),
                "bp_sys_end": subj_row.get("bp_sys_end"),
                "bp_dia_start": subj_row.get("bp_dia_start"),
                "bp_dia_end": subj_row.get("bp_dia_end"),
                "hr_1_start": subj_row.get("hr_1_start"),
                "hr_1_end": subj_row.get("hr_1_end"),
                "hr_2_start": subj_row.get("hr_2_start"),
                "hr_2_end": subj_row.get("hr_2_end"),
                "spo2_start": subj_row.get("spo2_start"),
                "spo2_end": subj_row.get("spo2_end"),
            },
            "demographics": {
                "age": subj_row.get("age"),
                "gender": subj_row.get("gender"),
                "height_cm": subj_row.get("height"),
                "weight_kg": subj_row.get("weight"),
            },
            "clinical_cvd_label": None,
            "quality_report": {
                "n_nan": nan_count,
                "hea_row_match": hea_row_match,
                "dt_med_ms": round(dt_med_ms, 3),
                "dt_max_ms": round(dt_max_ms, 3),
                "jitter_samples": jitter_count,
                "resampled_uniform": resample_uniform,
                "flatline_ppg_channels": flatlines,
                "acceptable": bool(nan_count == 0 and hea_row_match and not flatlines),
            },
        }
