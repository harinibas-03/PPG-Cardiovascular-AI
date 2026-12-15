"""
PPG Signal Quality Index (SQI) Assessment
=========================================
Automated artifact detection and signal quality classification to prevent
corrupt/noisy segments from entering feature extraction and machine learning pipelines.

Stage 2 Extension:
Includes optional IMU motion-aware SQI gating (`compute_motion_metrics`,
`compute_ppg_motion_coherence`, `evaluate_motion_aware_quality`) while preserving
100% backward compatibility for single-channel PPG calls without IMU inputs.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
from scipy import stats, signal as sp_signal

GRAVITY_MPS2 = 9.80665


def compute_skewness_sqi(signal: np.ndarray) -> float:
    """
    Skewness SQI (sSQI). Clean PPG signals exhibit a positive skewness due to the
    sharp systolic upstroke and slower diastolic runoff.
    """
    if len(signal) < 10 or np.all(signal == signal[0]):
        return 0.0
    return float(stats.skew(signal, bias=False))


def compute_kurtosis_sqi(signal: np.ndarray) -> float:
    """
    Kurtosis SQI (kSQI). Reflects the 'peakedness' of the pulse waveform.
    Clean physiological PPG typically exhibits kurtosis > 2.0.
    """
    if len(signal) < 10 or np.all(signal == signal[0]):
        return 0.0
    return float(stats.kurtosis(signal, fisher=False, bias=False))


def compute_power_sqi(signal: np.ndarray, fs: float, low_band: Tuple[float, float] = (0.7, 3.5)) -> float:
    """
    Relative Power SQI (pSQI). Ratio of power in the fundamental heart rate band (0.7 - 3.5 Hz)
    to total power in the cardiac-relevant band (0.5 - 8.0 Hz).
    """
    if len(signal) < int(fs * 2.0):
        return 0.0

    freqs, psd = sp_signal.welch(signal, fs=fs, nperseg=min(len(signal), int(fs * 4.0)))
    total_power = np.sum(psd[(freqs >= 0.5) & (freqs <= 8.0)])
    band_power = np.sum(psd[(freqs >= low_band[0]) & (freqs <= low_band[1])])

    if total_power <= 1e-12:
        return 0.0
    return float(np.clip(band_power / total_power, 0.0, 1.0))


def compute_perfusion_index(raw_signal: np.ndarray) -> float:
    """
    Perfusion Index (PI). Ratio of pulsatile blood flow (AC component) to non-pulsatile
    static blood volume (DC component), expressed as a percentage: (AC / DC) * 100.
    """
    sig = np.asarray(raw_signal, dtype=np.float64)
    if sig.size == 0:
        return 0.0
    dc = np.abs(np.mean(sig))
    if dc < 1e-6:
        return 0.0
    ac = (np.max(sig) - np.min(sig)) / 2.0
    return float((ac / dc) * 100.0)


def _to_accel_magnitude(accel: np.ndarray) -> np.ndarray:
    arr = np.asarray(accel, dtype=np.float64)
    if arr.size == 0:
        return np.array([], dtype=np.float64)
    if arr.ndim == 1:
        return np.abs(arr)
    if arr.ndim == 2 and arr.shape[1] >= 1:
        return np.linalg.norm(arr[:, :3], axis=1)
    return np.abs(arr.ravel())


def compute_motion_metrics(
    accel: Optional[np.ndarray] = None,
    gyro: Optional[np.ndarray] = None,
    fs_imu: Optional[float] = None,
    acc_units: str = "auto",
) -> Dict[str, Any]:
    """Compute standardized IMU motion intensity and regime metrics.

    Supports both ``g``-scaled (e.g., Empatica E4 / PPG-DaLiA) and ``m/s^2``-scaled
    (e.g., MPU-9250 / PulseTransitTime) accelerometer streams via automatic gravity
    scale detection when ``acc_units='auto'``.
    """
    metrics: Dict[str, Any] = {
        "has_imu": bool(accel is not None or gyro is not None),
        "acc_units_detected": "none",
        "acc_dyn_rms_g": 0.0,
        "acc_dyn_ptp_g": 0.0,
        "acc_cardiac_band_frac": 0.0,
        "gyro_rms_dps": 0.0,
        "motion_regime": "unknown",
        "motion_sqi_score": 1.0,
    }

    if accel is not None:
        mag = _to_accel_magnitude(accel)
        mag = mag[np.isfinite(mag)]
        if mag.size > 1:
            mag_mean = float(np.mean(mag))
            if acc_units == "mps2" or (acc_units == "auto" and mag_mean > 4.0):
                scale = GRAVITY_MPS2
                metrics["acc_units_detected"] = "mps2_normalized_to_g"
            else:
                scale = 1.0
                metrics["acc_units_detected"] = "g"

            mag_g = mag / scale
            dyn_g = mag_g - float(np.mean(mag_g))
            acc_rms_g = float(np.sqrt(np.mean(dyn_g ** 2)))
            acc_ptp_g = float(np.percentile(dyn_g, 95) - np.percentile(dyn_g, 5))

            metrics["acc_dyn_rms_g"] = round(acc_rms_g, 4)
            metrics["acc_dyn_ptp_g"] = round(acc_ptp_g, 4)

            if fs_imu is not None and fs_imu >= 8.0 and dyn_g.size >= int(fs_imu * 2.0):
                freqs, psd = sp_signal.welch(
                    dyn_g, fs=fs_imu, nperseg=min(dyn_g.size, int(fs_imu * 4.0))
                )
                tot = float(np.sum(psd))
                if tot > 1e-12:
                    band = float(np.sum(psd[(freqs >= 0.7) & (freqs <= 3.5)]))
                    metrics["acc_cardiac_band_frac"] = round(float(np.clip(band / tot, 0.0, 1.0)), 4)

    if gyro is not None:
        garr = np.asarray(gyro, dtype=np.float64)
        if garr.size > 0:
            gmag = np.linalg.norm(garr[:, :3], axis=1) if garr.ndim == 2 else np.abs(garr.ravel())
            gmag = gmag[np.isfinite(gmag)]
            if gmag.size > 0:
                metrics["gyro_rms_dps"] = round(float(np.sqrt(np.mean(gmag ** 2))), 4)

    acc_rms = metrics["acc_dyn_rms_g"]
    gyro_rms = metrics["gyro_rms_dps"]

    if accel is not None:
        if acc_rms < 0.05:
            regime = "stationary"
        elif acc_rms < 0.15:
            regime = "light_activity"
        elif acc_rms < 0.25:
            regime = "moderate_motion"
        else:
            regime = "vigorous_motion"
        metrics["motion_regime"] = regime

        acc_score = float(np.exp(-acc_rms / 0.15))
        if gyro is not None:
            gyro_score = float(np.exp(-gyro_rms / 1.0))
            score = 0.7 * acc_score + 0.3 * gyro_score
        else:
            score = acc_score
        metrics["motion_sqi_score"] = round(float(np.clip(score, 0.0, 1.0)), 4)
    elif gyro is not None:
        metrics["motion_regime"] = "stationary" if gyro_rms < 0.2 else "active_rotation"
        metrics["motion_sqi_score"] = round(float(np.clip(np.exp(-gyro_rms / 1.0), 0.0, 1.0)), 4)

    return metrics


def compute_ppg_motion_coherence(
    ppg_signal: np.ndarray,
    fs_ppg: float,
    accel: np.ndarray,
    fs_acc: Optional[float] = None,
) -> float:
    """Measure normalized spectral similarity between PPG and accelerometer in [0.7, 3.5] Hz.

    High values near 1.0 when motion is non-trivial indicate periodic stepping/motion
    contamination aliasing into the cardiac heart-rate band.
    """
    ppg = np.asarray(ppg_signal, dtype=np.float64).ravel()
    acc_mag = _to_accel_magnitude(accel)
    if ppg.size < int(fs_ppg * 2.0) or acc_mag.size < 8:
        return 0.0

    acc_dyn = acc_mag - np.mean(acc_mag)
    if np.std(ppg) < 1e-8 or np.std(acc_dyn) < 1e-8:
        return 0.0

    # Align accelerometer sequence to PPG sampling grid
    if acc_dyn.size != ppg.size:
        t_acc = np.linspace(0.0, 1.0, acc_dyn.size)
        t_ppg = np.linspace(0.0, 1.0, ppg.size)
        acc_aligned = np.interp(t_ppg, t_acc, acc_dyn)
    else:
        acc_aligned = acc_dyn

    nperseg = min(ppg.size, max(16, int(fs_ppg * 4.0)))
    freqs, psd_p = sp_signal.welch(ppg, fs=fs_ppg, nperseg=nperseg)
    _, psd_a = sp_signal.welch(acc_aligned, fs=fs_ppg, nperseg=nperseg)

    mask = (freqs >= 0.7) & (freqs <= 3.5)
    vp = psd_p[mask]
    va = psd_a[mask]
    if vp.size < 2:
        return 0.0

    denom = float(np.linalg.norm(vp) * np.linalg.norm(va))
    if denom <= 1e-12:
        return 0.0
    return round(float(np.clip(np.dot(vp, va) / denom, 0.0, 1.0)), 4)


def evaluate_motion_aware_quality(
    signal: np.ndarray,
    fs: float,
    accel: Optional[np.ndarray] = None,
    gyro: Optional[np.ndarray] = None,
    fs_imu: Optional[float] = None,
    min_power_sqi: float = 0.40,
    min_kurtosis: float = 1.8,
    max_motion_rms_g: float = 0.15,
    max_gyro_rms_dps: Optional[float] = 0.60,
    acc_units: str = "auto",
) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate PPG acceptability jointly with optical SQI and optional IMU motion gating."""
    ssqi = compute_skewness_sqi(signal)
    ksqi = compute_kurtosis_sqi(signal)
    psqi = compute_power_sqi(signal, fs)
    pi = compute_perfusion_index(signal)

    optical_acceptable = (psqi >= min_power_sqi) and (ksqi >= min_kurtosis) and (np.std(signal) > 1e-4)

    if accel is None and gyro is None:
        return bool(optical_acceptable), {
            "sSQI": round(ssqi, 4),
            "kSQI": round(ksqi, 4),
            "pSQI": round(psqi, 4),
            "perfusion_index": round(pi, 4),
            "is_acceptable": float(optical_acceptable),
        }

    metrics: Dict[str, Any] = {
        "sSQI": round(ssqi, 4),
        "kSQI": round(ksqi, 4),
        "pSQI": round(psqi, 4),
        "perfusion_index": round(pi, 4),
        "optical_acceptable": float(optical_acceptable),
    }

    imu_fs = fs_imu if fs_imu is not None else fs
    motion_info = compute_motion_metrics(accel=accel, gyro=gyro, fs_imu=imu_fs, acc_units=acc_units)
    coherence = compute_ppg_motion_coherence(signal, fs_ppg=fs, accel=accel, fs_acc=imu_fs) if accel is not None else 0.0

    acc_ok = True if accel is None else (motion_info["acc_dyn_rms_g"] <= max_motion_rms_g)
    gyro_ok = True if (gyro is None or max_gyro_rms_dps is None) else (motion_info["gyro_rms_dps"] <= max_gyro_rms_dps)
    motion_acceptable = bool(acc_ok and gyro_ok)
    joint_acceptable = bool(optical_acceptable and motion_acceptable)

    metrics.update(motion_info)
    metrics["ppg_acc_spectral_coherence"] = coherence
    metrics["motion_acceptable"] = float(motion_acceptable)
    metrics["is_acceptable"] = float(joint_acceptable)
    return joint_acceptable, metrics


def evaluate_signal_quality(
    signal: np.ndarray,
    fs: float,
    min_power_sqi: float = 0.40,
    min_kurtosis: float = 1.8,
    accel: Optional[np.ndarray] = None,
    gyro: Optional[np.ndarray] = None,
    fs_imu: Optional[float] = None,
    max_motion_rms_g: float = 0.15,
    max_gyro_rms_dps: Optional[float] = 0.60,
    acc_units: str = "auto",
) -> Tuple[bool, Dict[str, Any]]:
    """
    Assess overall acceptability of a PPG segment.

    Backward compatible with single-channel calls ``evaluate_signal_quality(signal, fs)``.
    When ``accel`` or ``gyro`` IMU arrays are supplied, applies joint optical + motion-aware
    gating via ``evaluate_motion_aware_quality``.
    """
    return evaluate_motion_aware_quality(
        signal=signal,
        fs=fs,
        accel=accel,
        gyro=gyro,
        fs_imu=fs_imu,
        min_power_sqi=min_power_sqi,
        min_kurtosis=min_kurtosis,
        max_motion_rms_g=max_motion_rms_g,
        max_gyro_rms_dps=max_gyro_rms_dps,
        acc_units=acc_units,
    )
