"""
Shared Subject-Level Validation, Signal Timing & Metrics Helpers for Stage 3
============================================================================
Provides leakage-free cross-validation, regression/Bland-Altman evaluation,
per-subject prediction aggregation, ECG R-peak & PAT/PTT extraction, and
in-fold covariate residualization utilities.
"""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from scipy import signal as sp_signal, stats
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from arohan_ppg_cvd.evaluation.metrics import compute_classification_metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute MAE, RMSE, R2, Pearson correlation, and Bland-Altman LoA."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if yt.size < 2:
        return {"n": int(yt.size), "mae": None, "rmse": None, "r2": None, "pearson_r": None}

    diff = yp - yt
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
        r_val, p_val = stats.pearsonr(yt, yp)
    else:
        r_val, p_val = 0.0, 1.0

    return {
        "n": int(yt.size),
        "mae": round(float(mean_absolute_error(yt, yp)), 3),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 3),
        "r2": round(float(r2_score(yt, yp)), 4),
        "pearson_r": round(float(r_val), 4),
        "pearson_p": round(float(p_val), 5),
        "bland_altman_bias": round(bias, 3),
        "bland_altman_sd": round(sd_diff, 3),
        "bland_altman_loa_low": round(bias - 1.96 * sd_diff, 3),
        "bland_altman_loa_high": round(bias + 1.96 * sd_diff, 3),
    }


def detect_ecg_rpeaks(ecg_signal: np.ndarray, fs: float) -> np.ndarray:
    """Detect QRS R-peaks on 1D ECG using 5-20 Hz bandpass + adaptive prominence."""
    sig = np.asarray(ecg_signal, dtype=np.float64).ravel()
    if sig.size < int(fs * 2.0) or not np.isfinite(sig).any():
        return np.array([], dtype=np.int64)

    sig = np.nan_to_num(sig, nan=float(np.nanmedian(sig)))
    nyq = 0.5 * fs
    low = max(1.0, 5.0) / nyq
    high = min(20.0, nyq * 0.90) / nyq
    if low >= high:
        return np.array([], dtype=np.int64)

    b, a = sp_signal.butter(3, [low, high], btype="bandpass")
    qrs = sp_signal.filtfilt(b, a, sig, padlen=min(sig.size - 1, 15))
    # Rectify or pick positive/negative dominant polarity
    if abs(np.percentile(qrs, 1)) > abs(np.percentile(qrs, 99)):
        qrs = -qrs

    min_dist = max(1, int(0.28 * fs))  # <= 214 BPM
    scale = float(np.percentile(qrs, 98) - np.percentile(qrs, 50))
    prom = max(1e-6, 0.35 * scale)
    peaks, _ = sp_signal.find_peaks(qrs, distance=min_dist, prominence=prom)
    return peaks.astype(np.int64)


def extract_pat_features(
    rpeaks: np.ndarray,
    ppg_signal: np.ndarray,
    fs: float,
    min_pat_ms: float = 100.0,
    max_pat_ms: float = 550.0,
) -> Dict[str, float]:
    """Compute ECG R-peak to PPG foot (max dPPG/dt) and systolic peak Pulse Arrival Times."""
    sig = np.asarray(ppg_signal, dtype=np.float64).ravel()
    if len(rpeaks) < 3 or sig.size < int(fs * 2.0):
        return {
            "pat_foot_mean_ms": np.nan,
            "pat_foot_std_ms": np.nan,
            "pat_peak_mean_ms": np.nan,
            "pat_peak_std_ms": np.nan,
            "pat_valid_beats": 0.0,
        }

    # Condition PPG gently to preserve timing phase cleanly
    nyq = 0.5 * fs
    b, a = sp_signal.butter(3, [0.5 / nyq, min(8.0, nyq * 0.9) / nyq], btype="bandpass")
    clean = sp_signal.filtfilt(b, a, np.nan_to_num(sig, nan=float(np.nanmedian(sig))))
    d1 = np.gradient(clean)

    i_min = max(1, int(round((min_pat_ms / 1000.0) * fs)))
    i_max = max(i_min + 2, int(round((max_pat_ms / 1000.0) * fs)))

    pat_feet: List[float] = []
    pat_peaks: List[float] = []
    for rp in rpeaks:
        s0 = int(rp) + i_min
        s1 = int(rp) + i_max
        if s1 >= clean.size:
            continue
        win_c = clean[s0:s1]
        win_d1 = d1[s0:s1]
        if np.ptp(win_c) < 1e-8:
            continue
        foot_rel = int(np.argmax(win_d1))
        peak_rel = int(np.argmax(win_c))
        if peak_rel >= foot_rel:
            pat_feet.append(((i_min + foot_rel) / fs) * 1000.0)
            pat_peaks.append(((i_min + peak_rel) / fs) * 1000.0)

    if len(pat_feet) < 2:
        return {
            "pat_foot_mean_ms": np.nan,
            "pat_foot_std_ms": np.nan,
            "pat_peak_mean_ms": np.nan,
            "pat_peak_std_ms": np.nan,
            "pat_valid_beats": float(len(pat_feet)),
        }

    return {
        "pat_foot_mean_ms": round(float(np.median(pat_feet)), 2),
        "pat_foot_std_ms": round(float(np.std(pat_feet)), 2),
        "pat_peak_mean_ms": round(float(np.median(pat_peaks)), 2),
        "pat_peak_std_ms": round(float(np.std(pat_peaks)), 2),
        "pat_valid_beats": float(len(pat_feet)),
    }


def extract_inter_ppg_ptt(
    proximal_ppg: np.ndarray,
    distal_ppg: np.ndarray,
    rpeaks: np.ndarray,
    fs: float,
    max_search_ms: float = 550.0,
) -> Dict[str, float]:
    """Compute pulse transit time (ms) from proximal PPG foot to distal PPG foot per beat."""
    p_prox = np.asarray(proximal_ppg, dtype=np.float64).ravel()
    p_dist = np.asarray(distal_ppg, dtype=np.float64).ravel()
    if len(rpeaks) < 3 or p_prox.size != p_dist.size or p_prox.size < int(fs * 2.0):
        return {"ptt_foot_mean_ms": np.nan, "ptt_foot_std_ms": np.nan, "ptt_valid_beats": 0.0}

    nyq = 0.5 * fs
    b, a = sp_signal.butter(3, [0.5 / nyq, min(10.0, nyq * 0.9) / nyq], btype="bandpass")
    d1_prox = np.gradient(sp_signal.filtfilt(b, a, p_prox))
    d1_dist = np.gradient(sp_signal.filtfilt(b, a, p_dist))

    i_min = max(1, int(round(0.08 * fs)))
    i_max = max(i_min + 2, int(round((max_search_ms / 1000.0) * fs)))

    ptt_vals: List[float] = []
    for rp in rpeaks:
        s0, s1 = int(rp) + i_min, int(rp) + i_max
        if s1 >= p_prox.size:
            continue
        f_prox = int(np.argmax(d1_prox[s0:s1]))
        f_dist = int(np.argmax(d1_dist[s0:s1]))
        delta_ms = ((f_dist - f_prox) / fs) * 1000.0
        # Physical forward wave delay check (-20ms to +150ms tolerance on short segment)
        if -20.0 <= delta_ms <= 150.0:
            ptt_vals.append(delta_ms)

    if len(ptt_vals) < 2:
        return {"ptt_foot_mean_ms": np.nan, "ptt_foot_std_ms": np.nan, "ptt_valid_beats": float(len(ptt_vals))}

    return {
        "ptt_foot_mean_ms": round(float(np.median(ptt_vals)), 2),
        "ptt_foot_std_ms": round(float(np.std(ptt_vals)), 2),
        "ptt_valid_beats": float(len(ptt_vals)),
    }


def run_subject_grouped_classification(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    estimator: Any,
    group_col: str = "participant_id",
    n_splits: int = 5,
    residualize_cols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run strictly subject-grouped CV with in-fold imputation, scaling, and optional residualization."""
    X_all = df[list(feature_cols)].to_numpy(dtype=np.float64)
    y_all = df[target_col].to_numpy(dtype=np.int64)
    groups = df[group_col].to_numpy()

    n_unique_groups = len(np.unique(groups))
    k = min(n_splits, n_unique_groups)
    if k < 2:
        raise ValueError("Need at least 2 distinct participants for subject-grouped CV.")

    cv = StratifiedGroupKFold(n_splits=k)
    oof_prob = np.full(len(df), np.nan, dtype=np.float64)
    oof_pred = np.full(len(df), -1, dtype=np.int64)

    cov_mat = None
    if residualize_cols:
        cov_mat = df[list(residualize_cols)].to_numpy(dtype=np.float64)

    for tr_idx, te_idx in cv.split(X_all, y_all, groups=groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx])), "Subject leakage detected!"
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_all[tr_idx])
        X_te = imp.transform(X_all[te_idx])

        if cov_mat is not None:
            cov_imp = SimpleImputer(strategy="median")
            C_tr = cov_imp.fit_transform(cov_mat[tr_idx])
            C_te = cov_imp.transform(cov_mat[te_idx])
            cov_scaler = StandardScaler()
            C_tr_s = cov_scaler.fit_transform(C_tr)
            C_te_s = cov_scaler.transform(C_te)
            # Fit linear residualizer strictly on healthy/control training rows if present, else all training rows
            ctrl_mask = y_all[tr_idx] == 0
            fit_mask = ctrl_mask if int(ctrl_mask.sum()) >= 5 else np.ones(len(tr_idx), dtype=bool)
            reg = Ridge(alpha=1.0)
            reg.fit(C_tr_s[fit_mask], X_tr[fit_mask])
            X_tr = X_tr - reg.predict(C_tr_s)
            X_te = X_te - reg.predict(C_te_s)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = clone(estimator)
        clf.fit(X_tr_s, y_all[tr_idx])
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_te_s)[:, 1]
        else:
            probs = clf.predict(X_te_s).astype(np.float64)
        oof_prob[te_idx] = probs
        oof_pred[te_idx] = (probs >= 0.5).astype(np.int64)

    win_metrics = compute_classification_metrics(y_all, oof_pred, oof_prob)

    # Aggregate strictly to per-subject predictions
    oof_df = df[[group_col, target_col]].copy()
    for col in (residualize_cols or []):
        if col in df.columns and col not in oof_df.columns:
            oof_df[col] = df[col]
    oof_df["oof_prob"] = oof_prob
    oof_df["oof_pred"] = oof_pred

    subj_agg: Dict[str, Any] = {
        target_col: "first",
        "oof_prob": "mean",
    }
    for col in (residualize_cols or []):
        if col in oof_df.columns:
            subj_agg[col] = "first"

    subj_df = oof_df.groupby(group_col, as_index=False).agg(subj_agg)
    subj_df["n_windows"] = oof_df.groupby(group_col).size().values
    subj_df["subj_pred"] = (subj_df["oof_prob"] >= 0.5).astype(np.int64)
    subj_metrics = compute_classification_metrics(
        subj_df[target_col].to_numpy(),
        subj_df["subj_pred"].to_numpy(),
        subj_df["oof_prob"].to_numpy(),
    )

    return {
        "window_level_metrics": win_metrics,
        "subject_level_metrics": subj_metrics,
        "per_subject_predictions": subj_df,
        "n_windows": int(len(df)),
        "n_subjects": int(len(subj_df)),
        "n_folds": k,
    }


def run_subject_grouped_regression(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    estimator: Any,
    group_col: str = "participant_id",
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Run strictly subject-grouped regression CV with in-fold imputation and scaling."""
    clean_df = df[df[target_col].notna()].copy().reset_index(drop=True)
    X_all = clean_df[list(feature_cols)].to_numpy(dtype=np.float64)
    y_all = clean_df[target_col].to_numpy(dtype=np.float64)
    groups = clean_df[group_col].to_numpy()

    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        raise ValueError("Need at least 2 distinct participants for subject-grouped regression CV.")

    cv = GroupKFold(n_splits=k)
    oof_pred = np.full(len(clean_df), np.nan, dtype=np.float64)

    for tr_idx, te_idx in cv.split(X_all, y_all, groups=groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx])), "Subject leakage detected!"
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_all[tr_idx])
        X_te = imp.transform(X_all[te_idx])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        reg = clone(estimator)
        reg.fit(X_tr_s, y_all[tr_idx])
        oof_pred[te_idx] = reg.predict(X_te_s)

    win_metrics = compute_regression_metrics(y_all, oof_pred)

    oof_df = clean_df[[group_col, target_col]].copy()
    oof_df["oof_pred"] = oof_pred
    oof_df["abs_err"] = np.abs(oof_df["oof_pred"] - oof_df[target_col])
    subj_df = oof_df.groupby(group_col, as_index=False).agg(
        target_mean=(target_col, "mean"),
        pred_mean=("oof_pred", "mean"),
        window_mae=("abs_err", "mean"),
        n_windows=(target_col, "count"),
    )
    subj_metrics = compute_regression_metrics(
        subj_df["target_mean"].to_numpy(),
        subj_df["pred_mean"].to_numpy(),
    )

    return {
        "window_level_metrics": win_metrics,
        "subject_level_metrics": subj_metrics,
        "per_subject_predictions": subj_df,
        "n_windows": int(len(clean_df)),
        "n_subjects": int(len(subj_df)),
        "n_folds": k,
    }
