"""
PPG-DaLiA Dataset Adapter
=========================
Read-only adapter and quality gate for the PPG-DaLiA (PPG Dataset for Motion
Compensation and Heart Rate Estimation in Daily Life Activities) cohort.

Dataset Provenance:
- Source: University of Siegen / UCI Machine Learning Repository (ID 495)
- Cohort: 15 subjects (S1-S15), ~36 hours total across daily life activities
- Modalities:
    * Wrist (Empatica E4): BVP PPG (64 Hz), 3-axis ACC (32 Hz), EDA (4 Hz), TEMP (4 Hz)
    * Chest (RespiBAN): ECG, 3-axis ACC, EMG, EDA, Temp, Resp (700 Hz)
    * Labels: ECG-derived R-peaks (700 Hz sample indices), windowed HR BPM (8s window, 2s stride),
              activity codes (4 Hz, codes 0-8)
- Clinical Scope Notice:
    PPG-DaLiA contains NO clinical cardiovascular disease diagnosis labels.
    Use strictly for motion-artifact quality gating, HR/PRV validation against ECG,
    and activity-state benchmarking. Original files on disk are never modified.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pickle
import logging
import numpy as np
from scipy import signal as sp_signal

from .base import BaseWearableAdapter

logger = logging.getLogger(__name__)

DEFAULT_PPG_DALIA_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "wearable_datasets"
    / "PPG-DaLiA"
    / "PPG_FieldStudy"
)

PPG_DALIA_SAMPLING_RATES: Dict[str, float] = {
    "wrist_bvp": 64.0,
    "wrist_acc": 32.0,
    "wrist_eda": 4.0,
    "wrist_temp": 4.0,
    "chest_ecg": 700.0,
    "chest_acc": 700.0,
    "chest_emg": 700.0,
    "chest_eda": 700.0,
    "chest_temp": 700.0,
    "chest_resp": 700.0,
    "activity": 4.0,
}

PPG_DALIA_ACTIVITY_MAP: Dict[int, str] = {
    0: "transient",
    1: "sitting",
    2: "ascending_descending_stairs",
    3: "table_soccer",
    4: "cycling",
    5: "driving",
    6: "lunch_break",
    7: "walking",
    8: "working",
}


class PPGDaliaAdapter(BaseWearableAdapter):
    """Read-only adapter for loading and validating PPG-DaLiA subject recordings."""

    DATASET_NAME = "ppg_dalia"
    LABEL_SCOPE = "heart_rate_and_activity_only"

    def __init__(self, data_dir: Optional[Union[str, Path]] = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_PPG_DALIA_DIR
        if (self.data_dir / "PPG_FieldStudy").is_dir():
            self.data_dir = self.data_dir / "PPG_FieldStudy"

    def list_subjects(self) -> List[str]:
        """Return sorted list of subject IDs (e.g., ['S1', ..., 'S15'])."""
        if not self.data_dir.exists():
            return []
        subjects = [
            p.name
            for p in self.data_dir.iterdir()
            if p.is_dir() and (p / f"{p.name}.pkl").is_file()
        ]
        return sorted(subjects, key=lambda s: int(s[1:]) if s[1:].isdigit() else 9999)

    def load_subject(
        self,
        subject_id: str,
        target_fs: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Load a single subject `.pkl` file in read-only mode with quality checks.

        Parameters
        ----------
        subject_id : str
            Local subject identifier such as ``'S1'``.
        target_fs : Optional[float]
            If provided, resamples wrist BVP, wrist ACC, and chest ECG to ``target_fs`` Hz.
            By default (`None`), native channel sampling rates are preserved cleanly.
        """
        pkl_path = self.data_dir / subject_id / f"{subject_id}.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"PPG-DaLiA pickle not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")

        sig = raw["signal"]
        wrist = sig["wrist"]
        chest = sig["chest"]

        w_bvp = np.asarray(wrist["BVP"], dtype=np.float32).ravel()
        w_acc = np.asarray(wrist["ACC"], dtype=np.float32)
        w_eda = np.asarray(wrist["EDA"], dtype=np.float32).ravel()
        w_temp = np.asarray(wrist["TEMP"], dtype=np.float32).ravel()

        c_ecg = np.asarray(chest["ECG"], dtype=np.float32).ravel()
        c_acc = np.asarray(chest["ACC"], dtype=np.float32)
        c_emg = np.asarray(chest["EMG"], dtype=np.float32).ravel()
        c_eda = np.asarray(chest["EDA"], dtype=np.float32).ravel()
        c_temp = np.asarray(chest["Temp"], dtype=np.float32).ravel()
        c_resp = np.asarray(chest["Resp"], dtype=np.float32).ravel()

        activity = np.asarray(raw["activity"], dtype=np.int32).ravel()
        hr_labels = np.asarray(raw["label"], dtype=np.float32).ravel()
        rpeaks = np.asarray(raw["rpeaks"], dtype=np.int64).ravel()

        duration_sec = float(len(w_bvp) / PPG_DALIA_SAMPLING_RATES["wrist_bvp"])
        sampling_rates = dict(PPG_DALIA_SAMPLING_RATES)

        # Quality gate checks across core modalities
        checks = {
            "wrist_bvp": self.check_array_quality(w_bvp, "wrist_bvp"),
            "wrist_acc": self.check_array_quality(w_acc, "wrist_acc"),
            "wrist_eda": self.check_array_quality(w_eda, "wrist_eda"),
            "wrist_temp": self.check_array_quality(w_temp, "wrist_temp"),
            "chest_ecg": self.check_array_quality(c_ecg, "chest_ecg"),
            "chest_resp": self.check_array_quality(c_resp, "chest_resp"),
            "hr_labels": self.check_array_quality(hr_labels, "hr_labels"),
        }
        total_invalid = sum(c["n_nan"] + c["n_inf"] for c in checks.values())
        dynamic_waveform_channels = {"wrist_bvp", "wrist_acc", "chest_ecg", "chest_resp"}
        flatlines = [k for k, c in checks.items() if k in dynamic_waveform_channels and c["is_flatline"]]

        # Verify expected length consistency across sampling rates
        ecg_fs_est = len(c_ecg) / duration_sec if duration_sec > 0 else 0.0
        acc_fs_est = len(w_acc) / duration_sec if duration_sec > 0 else 0.0
        fs_aligned = abs(ecg_fs_est - 700.0) < 1.0 and abs(acc_fs_est - 32.0) < 0.5

        if target_fs is not None and target_fs > 0:
            n_target = max(1, int(round(duration_sec * target_fs)))
            if abs(target_fs - 64.0) > 1e-6:
                w_bvp = sp_signal.resample(w_bvp, n_target).astype(np.float32)
            if abs(target_fs - 32.0) > 1e-6:
                w_acc = np.column_stack(
                    [sp_signal.resample(w_acc[:, i], n_target) for i in range(w_acc.shape[1])]
                ).astype(np.float32)
            if abs(target_fs - 700.0) > 1e-6:
                c_ecg = sp_signal.resample(c_ecg, n_target).astype(np.float32)
                rpeaks = np.clip(np.round(rpeaks * (target_fs / 700.0)).astype(np.int64), 0, n_target - 1)
            sampling_rates["wrist_bvp"] = float(target_fs)
            sampling_rates["wrist_acc"] = float(target_fs)
            sampling_rates["chest_ecg"] = float(target_fs)

        q = raw.get("questionnaire", {}) or {}
        demographics = {
            "age": float(q["AGE"]) if q.get("AGE") is not None else None,
            "sex": str(q.get("Gender", "")).strip().upper() or None,
            "height_cm": float(q["HEIGHT"]) if q.get("HEIGHT") is not None else None,
            "weight_kg": float(q["WEIGHT"]) if q.get("WEIGHT") is not None else None,
            "skin_type_fitzpatrick": int(q["SKIN"]) if q.get("SKIN") is not None else None,
            "sport_level": int(q["SPORT"]) if q.get("SPORT") is not None else None,
        }

        return {
            "dataset": self.DATASET_NAME,
            "label_scope": self.LABEL_SCOPE,
            "participant_id": f"{self.DATASET_NAME}:{subject_id}",
            "local_subject_id": subject_id,
            "duration_sec": round(duration_sec, 3),
            "sampling_rates": sampling_rates,
            "signals": {
                "wrist_bvp": w_bvp,
                "wrist_acc": w_acc,
                "wrist_eda": w_eda,
                "wrist_temp": w_temp,
                "chest_ecg": c_ecg,
                "chest_acc": c_acc,
                "chest_emg": c_emg,
                "chest_eda": c_eda,
                "chest_temp": c_temp,
                "chest_resp": c_resp,
            },
            "labels": {
                "hr_bpm_windows": hr_labels,
                "rpeaks_ecg_indices": rpeaks,
                "activity_codes": activity,
                "activity_map": PPG_DALIA_ACTIVITY_MAP,
            },
            "demographics": demographics,
            "clinical_cvd_label": None,
            "quality_report": {
                "total_nan_or_inf": total_invalid,
                "flatline_channels": flatlines,
                "fs_aligned": fs_aligned,
                "acceptable": bool(total_invalid == 0 and fs_aligned and not flatlines),
                "channel_checks": checks,
            },
        }

    def extract_windows(
        self,
        subject_id: str,
        window_sec: float = 8.0,
        stride_sec: float = 2.0,
    ) -> List[Dict[str, Any]]:
        """Slice wrist PPG & ACC into windows aligned with DaLiA's 8s/2s ground-truth HR labels."""
        rec = self.load_subject(subject_id)
        bvp = rec["signals"]["wrist_bvp"]
        acc = rec["signals"]["wrist_acc"]
        act = rec["labels"]["activity_codes"]
        hr_labels = rec["labels"]["hr_bpm_windows"]

        fs_bvp = rec["sampling_rates"]["wrist_bvp"]
        fs_acc = rec["sampling_rates"]["wrist_acc"]
        fs_act = rec["sampling_rates"]["activity"]

        win_bvp = int(round(window_sec * fs_bvp))
        step_bvp = int(round(stride_sec * fs_bvp))
        win_acc = int(round(window_sec * fs_acc))
        step_acc = int(round(stride_sec * fs_acc))
        win_act = int(round(window_sec * fs_act))
        step_act = int(round(stride_sec * fs_act))

        n_possible = min(
            len(hr_labels),
            max(0, (len(bvp) - win_bvp) // step_bvp + 1),
            max(0, (len(acc) - win_acc) // step_acc + 1),
        )
        windows: List[Dict[str, Any]] = []
        for idx in range(n_possible):
            b0, b1 = idx * step_bvp, idx * step_bvp + win_bvp
            a0, a1 = idx * step_acc, idx * step_acc + win_acc
            c0, c1 = idx * step_act, idx * step_act + win_act
            act_slice = act[c0:c1]
            act_code = int(np.bincount(act_slice).argmax()) if len(act_slice) > 0 else 0
            windows.append({
                "participant_id": rec["participant_id"],
                "window_idx": idx,
                "wrist_bvp": bvp[b0:b1],
                "wrist_acc": acc[a0:a1],
                "hr_bpm_ground_truth": float(hr_labels[idx]),
                "activity_code": act_code,
                "activity_name": PPG_DALIA_ACTIVITY_MAP.get(act_code, "unknown"),
            })
        return windows
