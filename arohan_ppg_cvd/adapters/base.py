"""
Shared Base Utilities & Cohort-Isolation Contracts for Wearable Dataset Adapters
==================================================================================
Provides uniform cohort namespacing, array quality diagnostics, and leakage-free
subject-grouped dataset splitting across independent research cohorts.
"""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


class BaseWearableAdapter:
    """Common boundary and splitting contract for dataset-isolated adapters."""

    DATASET_NAME: str = "base"
    LABEL_SCOPE: str = "unspecified"

    @classmethod
    def format_participant_id(cls, local_subject_id: Any) -> str:
        """Create a dataset-namespaced participant ID preventing cross-cohort collisions."""
        return f"{cls.DATASET_NAME}:{str(local_subject_id).strip()}"

    @staticmethod
    def check_array_quality(arr: np.ndarray, name: str) -> Dict[str, Any]:
        """Compute NaN/Inf and flatline quality metrics on a numeric signal array."""
        arr_f = np.asarray(arr, dtype=np.float64)
        n_nan = int(np.isnan(arr_f).sum())
        n_inf = int(np.isinf(arr_f).sum())
        finite = arr_f[np.isfinite(arr_f)]
        std_val = float(np.std(finite)) if finite.size > 0 else 0.0
        return {
            "channel": name,
            "shape": tuple(arr.shape),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "std": std_val,
            "is_flatline": bool(std_val < 1e-8),
        }

    @staticmethod
    def split_by_subject(
        df: pd.DataFrame,
        test_size: float = 0.25,
        random_state: int = 42,
        group_col: str = "participant_id",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Subject-grouped train/test split guaranteeing zero intra-subject leakage."""
        if group_col not in df.columns:
            raise ValueError(f"Grouping column '{group_col}' not found in DataFrame.")
        if df[group_col].nunique() < 2:
            raise ValueError("At least 2 distinct participants are required for subject-grouped splitting.")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr_idx, te_idx = next(gss.split(df, groups=df[group_col]))
        tr = df.iloc[tr_idx].copy().reset_index(drop=True)
        te = df.iloc[te_idx].copy().reset_index(drop=True)
        assert set(tr[group_col]).isdisjoint(set(te[group_col])), "Subject leakage detected!"
        return tr, te
