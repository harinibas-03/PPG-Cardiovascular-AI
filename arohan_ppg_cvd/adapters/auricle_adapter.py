"""
Auricle Cardiovascular & Hemodynamic Dataset Adapter
=====================================================
Read-only adapter and quality gate for the PhysioNet Auricle v1.0.0 dataset.

Dataset Provenance:
- Source: PhysioNet (`auricle/1.0.0`, ODC-By 1.0)
- Cohort: 70 subjects (42 Healthy Controls `HC`, 28 Heart Failure Cohort `HFC`),
          107 WFDB sessions (~56.74 hours total @ 1000.0 Hz)
- Channel Schema Caution:
    Audit verified 5 distinct WFDB channel schemas across the 107 sessions
    (e.g., 8 sessions omit `SVR`, 3 omit `Activity_Annotations`, `HC_1_1` omits both
    + `CNAP_Annotations`, and `HC_6_2` contains 32 channels with duplicate aliases).
    This adapter indexes all WFDB channels strictly BY CHANNEL NAME, never by index.
- Confounding & Clinical Scope Notice:
    HC age mean is 27.4 yrs (19-57) vs HFC age mean 51.2 yrs (21-79). Always pair
    full-cohort evaluation with age-matched subgroup auditing (`get_age_matched_subjects`).
    Original files on disk are never modified.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import re
import logging
import numpy as np
import pandas as pd
from .base import BaseWearableAdapter

logger = logging.getLogger(__name__)

DEFAULT_AURICLE_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "wearable_datasets"
    / "Auricle"
)

WFDB_INT32_NAN = -2147483648

AURICLE_CHANNEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "PPG_Finger": ("PPG_Finger", "Finger"),
    "PPG_Ear": ("PPG_Ear",),
    "ECG": ("ECG",),
    "Accelerometer_X": ("Accelerometer_X", "AccX"),
    "Accelerometer_Y": ("Accelerometer_Y", "AccY"),
    "Accelerometer_Z": ("Accelerometer_Z", "AccZ"),
    "Respiration_Belt": ("Respiration_Belt", "Respiratory_Belt"),
    "Systolic_BP": ("Systolic_BP", "SBP"),
    "Diastolic_BP": ("Diastolic_BP", "DBP"),
    "Mean_BP": ("Mean_BP", "MBP"),
    "Heart_Rate": ("Heart_Rate", "HR"),
    "Cardiac_Output": ("Cardiac_Output", "Output"),
    "Stroke_Volume": ("Stroke_Volume", "Volume"),
    "SVR": ("SVR",),
    "NIBP": ("NIBP",),
    "Digital_Stethoscope": ("Digital_Stethoscope",),
    "Earbud_Left": ("Earbud_Left",),
    "Earbud_Right": ("Earbud_Right",),
    "Activity_Annotations": ("Activity_Annotations",),
    "CNAP_Annotations": ("CNAP_Annotations",),
}

HEMODYNAMIC_CHANNELS = (
    "Systolic_BP",
    "Diastolic_BP",
    "Mean_BP",
    "Heart_Rate",
    "Cardiac_Output",
    "Stroke_Volume",
    "SVR",
)


def parse_wfdb_header(hea_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an Auricle WFDB `.hea` header file by channel name and gain/baseline."""
    hea_path = Path(hea_path)
    lines = [
        l.strip()
        for l in hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty WFDB header: {hea_path}")

    top = lines[0].split()
    record_name = top[0]
    n_signals = int(top[1])
    fs = float(top[2])
    n_samples = int(top[3])

    channels: List[Dict[str, Any]] = []
    for idx, line in enumerate(lines[1 : 1 + n_signals]):
        parts = line.split()
        dat_file = parts[0]
        fmt = int(parts[1])
        gain_field = parts[2]
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)(?:\(([+-]?\d+)\))?(?:/(.+))?$", gain_field)
        if m:
            gain = float(m.group(1))
            baseline = int(m.group(2)) if m.group(2) is not None else int(parts[4])
            unit = m.group(3) or "mV"
        else:
            gain = 1.0
            baseline = 0
            unit = "mV"
        cname = parts[-1]
        channels.append({
            "index": idx,
            "name": cname,
            "dat_file": dat_file,
            "format": fmt,
            "gain": gain,
            "baseline": baseline,
            "unit": unit,
        })

    return {
        "record_name": record_name,
        "n_signals": n_signals,
        "fs": fs,
        "n_samples": n_samples,
        "channels": channels,
        "channel_names": [c["name"] for c in channels],
    }


class AuricleAdapter(BaseWearableAdapter):
    """Read-only adapter and quality gate for PhysioNet Auricle v1.0.0."""

    DATASET_NAME = "auricle"
    LABEL_SCOPE = "clinical_heart_failure_and_hemodynamics"

    def __init__(self, data_dir: Optional[Union[str, Path]] = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_AURICLE_DIR

    def load_activity_labels(self) -> Dict[int, str]:
        """Load activity code map from `activity_labels.csv`."""
        act_path = self.data_dir / "activity_labels.csv"
        if not act_path.is_file():
            return {
                0: "rest",
                1: "breath_hold",
                2: "valsalva",
                3: "exercise",
                4: "cold_pressor",
                9: "not_applicable",
            }
        df = pd.read_csv(act_path)
        return {
            int(r["activity_number"]): str(r["activity_name"]).strip()
            for _, r in df.iterrows()
        }

    def load_demographics(self) -> pd.DataFrame:
        """Load and sanitize `demographics.csv` (converts `'NOT FOUND'` and `'%'` strings)."""
        demo_path = self.data_dir / "demographics.csv"
        if not demo_path.is_file():
            raise FileNotFoundError(f"Auricle demographics.csv not found at {demo_path}")

        df = pd.read_csv(demo_path, na_values=["NOT FOUND", "not found", "N/A", ""])
        df["local_subject_id"] = df["ID"].astype(str).str.strip()
        df["participant_id"] = self.DATASET_NAME + ":" + df["local_subject_id"]
        df["Cohort"] = df["Cohort"].astype(str).str.strip()
        df["binary_hf_label"] = (df["Cohort"] == "HFC").astype(int)
        df["Gender"] = df["Gender"].astype(str).str.strip().str.lower()

        if "LV ejection fraction" in df.columns:
            lvef_str = df["LV ejection fraction"].astype(str).str.replace("%", "", regex=False).str.strip()
            df["lvef_pct"] = pd.to_numeric(lvef_str, errors="coerce")

        if "NYHA Class" in df.columns:
            df["nyha_class_num"] = pd.to_numeric(df["NYHA Class"], errors="coerce")

        comorb_cols = [
            "Previous Myocardial Infarction",
            "Previous Hypertension",
            "Previous Diabetes Mellitus",
            "Previous Atrial Fibrillation",
            "Implantable Cardioverter Defibrillator",
            "Cardiac Resynchronisation Therapy",
        ]
        for col in comorb_cols:
            if col in df.columns:
                df[col] = df[col].map({"present": True, "absent": False})

        return df

    def get_age_matched_subjects(self, min_age: float = 21.0, max_age: float = 57.0) -> pd.DataFrame:
        """Return HC + HFC demographic subset within overlapping age bounds to mitigate age confounding."""
        df = self.load_demographics()
        return df[(df["Age"] >= min_age) & (df["Age"] <= max_age)].copy().reset_index(drop=True)

    def list_sessions(self) -> List[str]:
        """Return sorted list of WFDB session paths relative to `data/` (e.g. 'HC_10_1/HC_10_1')."""
        rec_file = self.data_dir / "RECORDS"
        if rec_file.is_file():
            return sorted(l.strip() for l in rec_file.read_text(encoding="utf-8").splitlines() if l.strip())
        data_root = self.data_dir / "data"
        if not data_root.is_dir():
            return []
        return sorted(
            f"{p.parent.name}/{p.stem}" for p in data_root.glob("*/*.hea")
        )

    @staticmethod
    def _resolve_channel_entry(
        header: Dict[str, Any],
        requested_name: str,
    ) -> Optional[Dict[str, Any]]:
        by_name = {c["name"]: c for c in header["channels"]}
        if requested_name in by_name:
            return by_name[requested_name]
        for alias in AURICLE_CHANNEL_ALIASES.get(requested_name, ()):
            if alias in by_name:
                return by_name[alias]
        return None

    def load_session(
        self,
        session_rel: str,
        channels: Optional[Sequence[str]] = None,
        start_sec: float = 0.0,
        duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Load one Auricle WFDB session by channel name using zero-copy memory mapping.

        Parameters
        ----------
        session_rel : str
            Session path relative to `data/`, e.g. ``'HC_10_1/HC_10_1'`` or ``'HFC_1_1'``.
        channels : Optional[Sequence[str]]
            Channels to decode. Defaults to core wearable + hemodynamic channels present in session.
        start_sec : float
            Start offset in seconds for bounded memory slicing.
        duration_sec : Optional[float]
            Optional window length in seconds. ``None`` reads through end of recording.
        """
        norm_rel = session_rel.strip().replace("\\", "/")
        if "/" not in norm_rel:
            norm_rel = f"{norm_rel}/{norm_rel}"

        hea_path = self.data_dir / "data" / f"{norm_rel}.hea"
        if not hea_path.is_file():
            raise FileNotFoundError(f"Auricle WFDB header not found: {hea_path}")

        header = parse_wfdb_header(hea_path)
        fs = header["fs"]
        n_samp = header["n_samples"]
        n_sig = header["n_signals"]

        dat_name = header["channels"][0]["dat_file"]
        dat_path = hea_path.parent / dat_name
        if not dat_path.is_file():
            raise FileNotFoundError(f"Auricle WFDB signal binary not found: {dat_path}")

        expected_bytes = n_samp * n_sig * 4
        actual_bytes = dat_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"WFDB byte size mismatch in {dat_path}: expected {expected_bytes}, got {actual_bytes}"
            )

        i0 = max(0, int(round(start_sec * fs)))
        i1 = n_samp if duration_sec is None else min(n_samp, i0 + max(1, int(round(duration_sec * fs))))
        if i0 >= n_samp:
            raise ValueError(f"start_sec={start_sec} exceeds session duration ({n_samp / fs:.1f}s)")

        mm = np.memmap(dat_path, dtype="<i4", mode="r", shape=(n_samp, n_sig))
        requested = list(channels) if channels is not None else [
            "PPG_Finger", "PPG_Ear", "ECG",
            "Accelerometer_X", "Accelerometer_Y", "Accelerometer_Z",
            "Respiration_Belt", "Systolic_BP", "Diastolic_BP", "Mean_BP",
            "Heart_Rate", "Cardiac_Output", "Stroke_Volume", "SVR",
            "Activity_Annotations",
        ]

        decoded: Dict[str, np.ndarray] = {}
        missing_channels: List[str] = []
        sentinel_counts: Dict[str, int] = {}
        cnap_zero_fractions: Dict[str, float] = {}
        flatlines: List[str] = []

        for req_name in requested:
            entry = self._resolve_channel_entry(header, req_name)
            if entry is None:
                missing_channels.append(req_name)
                continue

            raw_slice = mm[i0:i1, entry["index"]].copy()
            sentinel_mask = (raw_slice == WFDB_INT32_NAN) & (entry["baseline"] != WFDB_INT32_NAN)
            n_sent = int(sentinel_mask.sum())
            if n_sent > 0:
                sentinel_counts[req_name] = n_sent

            phys = ((raw_slice.astype(np.float64) - float(entry["baseline"])) / float(entry["gain"])).astype(np.float32)
            if n_sent > 0:
                phys[sentinel_mask] = np.nan

            if req_name in HEMODYNAMIC_CHANNELS:
                zero_frac = float(np.mean(phys <= 0.0))
                if zero_frac > 0.0:
                    cnap_zero_fractions[req_name] = round(zero_frac, 4)

            if float(np.nanstd(phys)) < 1e-8:
                flatlines.append(req_name)

            decoded[req_name] = phys

        del mm

        # Parse cohort + subject from session name (e.g. HC_10_1 -> cohort=HC, local_subject_id=HC_10)
        stem = norm_rel.split("/")[-1]
        parts = stem.split("_")
        cohort = parts[0] if len(parts) >= 2 else "UNKNOWN"
        local_subject_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else stem
        session_num = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1

        demo_meta: Dict[str, Any] = {}
        demo_path = self.data_dir / "demographics.csv"
        if demo_path.is_file():
            demo_df = self.load_demographics()
            m_row = demo_df[demo_df["local_subject_id"] == local_subject_id]
            if not m_row.empty:
                demo_meta = m_row.iloc[0].to_dict()

        binary_hf_label = 1 if cohort == "HFC" else (0 if cohort == "HC" else None)

        return {
            "dataset": self.DATASET_NAME,
            "label_scope": self.LABEL_SCOPE,
            "participant_id": f"{self.DATASET_NAME}:{local_subject_id}",
            "local_subject_id": local_subject_id,
            "session_id": stem,
            "session_num": session_num,
            "cohort": cohort,
            "clinical_hf_label": binary_hf_label,
            "sampling_rate": float(fs),
            "total_duration_sec": round(float(n_samp / fs), 3),
            "slice_duration_sec": round(float((i1 - i0) / fs), 3),
            "available_channels": header["channel_names"],
            "signals": decoded,
            "demographics": demo_meta,
            "activity_map": self.load_activity_labels(),
            "quality_report": {
                "wfdb_bytes_verified": True,
                "schema_channel_count": n_sig,
                "missing_requested_channels": missing_channels,
                "sentinel_counts": sentinel_counts,
                "cnap_recalibration_zero_fractions": cnap_zero_fractions,
                "flatline_channels": flatlines,
                "acceptable": bool(
                    "PPG_Finger" in decoded
                    and "ECG" in decoded
                    and "PPG_Finger" not in flatlines
                ),
            },
        }
