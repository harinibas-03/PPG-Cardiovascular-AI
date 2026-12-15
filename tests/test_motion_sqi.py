"""
Unit Tests for Stage 2: Motion-Aware SQI & Single-Channel Backward Compatibility.
"""

import numpy as np

from arohan_ppg_cvd.features.extractor import PPGFeatureExtractor
from arohan_ppg_cvd.preprocessing.filters import clean_ppg_signal
from arohan_ppg_cvd.preprocessing.normalization import normalize_signal
from arohan_ppg_cvd.preprocessing.sqi import (
    compute_motion_metrics,
    compute_ppg_motion_coherence,
    evaluate_motion_aware_quality,
    evaluate_signal_quality,
)


def _make_clean_ppg(fs: float = 64.0, dur: float = 10.0, hr_bpm: float = 72.0) -> np.ndarray:
    t = np.linspace(0.0, dur, int(fs * dur), endpoint=False)
    phase = (t * (hr_bpm / 60.0)) % 1.0
    sig = np.exp(-((phase - 0.20) ** 2) / 0.008) + 0.35 * np.exp(-((phase - 0.42) ** 2) / 0.015)
    clean = clean_ppg_signal(sig.astype(np.float32), fs=fs)
    return normalize_signal(clean, method="z_score")


def test_single_channel_backward_compatibility_exact_keys():
    ppg = _make_clean_ppg(fs=30.0, dur=10.0)
    ok_legacy, metrics_legacy = evaluate_signal_quality(ppg, fs=30.0)
    assert isinstance(ok_legacy, bool)
    assert ok_legacy is True
    # Exact 5 legacy keys so feature vector dimensions in trained models never drift
    assert set(metrics_legacy.keys()) == {"sSQI", "kSQI", "pSQI", "perfusion_index", "is_acceptable"}

    extractor = PPGFeatureExtractor(default_fs=30.0)
    feats = extractor.extract_from_signal(ppg, fs=30.0)
    assert feats is not None
    assert feats["is_acceptable"] == 1.0


def test_compute_motion_metrics_auto_unit_normalization():
    n = 640
    # Stationary 1g accelerometer (DaLiA style)
    acc_g = np.tile([0.0, 0.0, 1.0], (n, 1)) + np.random.RandomState(42).normal(0, 0.005, (n, 3))
    m_g = compute_motion_metrics(accel=acc_g, fs_imu=64.0, acc_units="auto")
    assert m_g["acc_units_detected"] == "g"
    assert m_g["acc_dyn_rms_g"] < 0.02
    assert m_g["motion_regime"] == "stationary"
    assert m_g["motion_sqi_score"] > 0.85

    # Stationary 9.81 m/s^2 accelerometer (PTT MPU-9250 style)
    acc_mps2 = acc_g * 9.80665
    m_mps2 = compute_motion_metrics(accel=acc_mps2, fs_imu=64.0, acc_units="auto")
    assert m_mps2["acc_units_detected"] == "mps2_normalized_to_g"
    assert np.isclose(m_mps2["acc_dyn_rms_g"], m_g["acc_dyn_rms_g"], atol=1e-3)
    assert m_mps2["motion_regime"] == "stationary"


def test_rhythmic_motion_artifact_rejected_even_when_psqi_high():
    fs = 64.0
    dur = 10.0
    t = np.linspace(0.0, dur, int(fs * dur), endpoint=False)
    # Sharp periodic 1.8 Hz stepping artifact (kurtosis > 2.0) inside cardiac band
    phase = (t * 1.8) % 1.0
    stepping = np.exp(-((phase - 0.25) ** 2) / 0.008)
    ppg_corrupted = normalize_signal(clean_ppg_signal(stepping.astype(np.float32), fs=fs), method="z_score")

    # Vertical 1.8 Hz rhythmic wrist/footstrike acceleration (~0.35g dynamic RMS)
    acc = np.column_stack([
        np.zeros_like(t),
        np.zeros_like(t),
        1.0 + 0.5 * np.sin(2 * np.pi * 1.8 * t),
    ])
    gyro = np.column_stack([1.2 * np.sin(2 * np.pi * 1.8 * t), np.zeros_like(t), np.zeros_like(t)])

    # Legacy single-channel SQI is fooled by periodic stepping in cardiac band
    opt_ok, opt_metrics = evaluate_signal_quality(ppg_corrupted, fs=fs)
    assert opt_metrics["pSQI"] >= 0.40
    assert opt_ok is True

    # Motion-aware SQI detects both excessive motion & spectral coherence and rejects it
    mot_ok, mot_metrics = evaluate_signal_quality(ppg_corrupted, fs=fs, accel=acc, gyro=gyro, fs_imu=fs)
    assert mot_ok is False
    assert mot_metrics["optical_acceptable"] == 1.0
    assert mot_metrics["motion_acceptable"] == 0.0
    assert mot_metrics["motion_regime"] == "vigorous_motion"
    assert mot_metrics["ppg_acc_spectral_coherence"] > 0.7


def test_stationary_gyro_only_and_explicit_wrapper():
    ppg = _make_clean_ppg(fs=50.0, dur=8.0)
    gyro_still = np.random.RandomState(0).normal(0, 0.02, (400, 3))
    ok_still, m_still = evaluate_motion_aware_quality(ppg, fs=50.0, gyro=gyro_still, fs_imu=50.0)
    assert ok_still is True
    assert m_still["motion_acceptable"] == 1.0

    gyro_fast = np.full((400, 3), 1.5)
    ok_fast, m_fast = evaluate_motion_aware_quality(ppg, fs=50.0, gyro=gyro_fast, fs_imu=50.0)
    assert ok_fast is False
    assert m_fast["motion_acceptable"] == 0.0


def test_ppg_motion_coherence_bounds():
    ppg = _make_clean_ppg(fs=64.0, dur=8.0, hr_bpm=60.0)
    t = np.linspace(0.0, 8.0, 256, endpoint=False)  # 32 Hz accel
    acc_uncorr = np.column_stack([np.zeros_like(t), np.zeros_like(t), np.ones_like(t)])
    coh_zero = compute_ppg_motion_coherence(ppg, fs_ppg=64.0, accel=acc_uncorr, fs_acc=32.0)
    assert coh_zero == 0.0

    acc_sync = np.column_stack([np.zeros_like(t), np.zeros_like(t), 1.0 + 0.3 * np.sin(2 * np.pi * 1.0 * t)])
    coh_high = compute_ppg_motion_coherence(ppg, fs_ppg=64.0, accel=acc_sync, fs_acc=32.0)
    assert 0.0 <= coh_high <= 1.0
    assert coh_high > 0.5
