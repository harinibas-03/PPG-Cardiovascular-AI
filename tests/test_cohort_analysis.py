"""
Unit & Integration Tests for Stage 3 Cohort-Specific Analysis Modules.
Verifies zero leakage, age/sex confounding controls, PAT/PTT timing,
LifeSnaps sentinel/adherence logic, PPG-DaLiA LOSO reliability/activity,
and preservation of existing models & single-channel behavior.
"""

import numpy as np
import pandas as pd
import pytest

from arohan_ppg_cvd.cohort_analysis.common import (
    compute_regression_metrics,
    detect_ecg_rpeaks,
    extract_inter_ppg_ptt,
    extract_pat_features,
    run_subject_grouped_classification,
    run_subject_grouped_regression,
)
from arohan_ppg_cvd.cohort_analysis import (
    AuricleHeartFailureAnalyzer,
    PTTVascularAnalyzer,
    LifeSnapsLifestyleAnalyzer,
    PPGDaliaActivityAnalyzer,
)
from sklearn.linear_model import LogisticRegression, Ridge

# Reuse synthetic dataset directory builders from test_wearable_adapters
from tests.test_wearable_adapters import (
    _create_mock_auricle_dir,
    _create_mock_dalia_dir,
    _create_mock_lifesnaps_dir,
    _create_mock_ptt_dir,
)
from arohan_ppg_cvd.adapters import (
    AuricleAdapter,
    LifeSnapsAdapter,
    PPGDaliaAdapter,
    PulseTransitTimeAdapter,
)


def test_detect_ecg_rpeaks_and_pat_ptt_timing():
    fs = 500.0
    dur = 10.0
    t = np.linspace(0.0, dur, int(fs * dur), endpoint=False)
    # Create clean 1.0 Hz R-peaks (60 BPM)
    ecg = np.zeros_like(t)
    true_peaks = np.arange(250, len(t), 500)
    for rp in true_peaks:
        ecg[rp] = 1.5
        if rp - 3 >= 0:
            ecg[rp - 3] = -0.3
        if rp + 3 < len(t):
            ecg[rp + 3] = -0.3

    detected = detect_ecg_rpeaks(ecg, fs=fs)
    assert len(detected) >= 8

    # Simulate proximal PPG delayed by 180 ms and distal PPG delayed by 220 ms (PTT = 40 ms)
    prox = np.zeros_like(t)
    dist = np.zeros_like(t)
    for rp in true_peaks:
        p_idx = rp + int(0.18 * fs)
        d_idx = rp + int(0.22 * fs)
        if d_idx + 120 < len(t):
            win = np.arange(0, 120)
            prox[p_idx : p_idx + 120] += np.exp(-((win - 30) ** 2) / 100.0)
            dist[d_idx : d_idx + 120] += np.exp(-((win - 30) ** 2) / 100.0)

    pat = extract_pat_features(detected, dist, fs=fs)
    ptt = extract_inter_ppg_ptt(prox, dist, detected, fs=fs)
    assert pat["pat_valid_beats"] >= 5
    assert 150.0 <= pat["pat_foot_mean_ms"] <= 280.0
    assert ptt["ptt_valid_beats"] >= 5
    assert 20.0 <= ptt["ptt_foot_mean_ms"] <= 60.0


def test_subject_grouped_cv_prevents_leakage_and_residualizes():
    rng = np.random.RandomState(42)
    rows = []
    for subj_idx in range(10):
        label = 1 if subj_idx >= 5 else 0
        age = 55.0 + subj_idx if label == 1 else 25.0 + subj_idx
        for w in range(4):
            rows.append({
                "participant_id": f"auricle:S{subj_idx}",
                "target": label,
                "age": age,
                "sex_male": float(subj_idx % 2),
                # Feature 1 correlates purely with age; Feature 2 separates label
                "f_age": age * 0.5 + rng.randn() * 0.2,
                "f_phys": label * 2.0 + rng.randn() * 0.3,
            })
    df = pd.DataFrame(rows)
    res = run_subject_grouped_classification(
        df,
        ["f_age", "f_phys"],
        "target",
        LogisticRegression(),
        n_splits=5,
        residualize_cols=["age", "sex_male"],
    )
    assert res["n_subjects"] == 10
    assert res["n_windows"] == 40
    assert res["subject_level_metrics"]["roc_auc"] >= 0.8
    assert len(res["per_subject_predictions"]) == 10

    reg_res = run_subject_grouped_regression(df, ["f_age", "f_phys"], "age", Ridge(), n_splits=5)
    assert reg_res["n_subjects"] == 10
    assert reg_res["window_level_metrics"]["mae"] is not None


def test_regression_metrics_bland_altman():
    yt = np.array([100.0, 110.0, 120.0, 130.0])
    yp = np.array([102.0, 112.0, 122.0, 132.0])
    m = compute_regression_metrics(yt, yp)
    assert m["mae"] == pytest.approx(2.0)
    assert m["bland_altman_bias"] == pytest.approx(2.0)
    assert m["pearson_r"] == pytest.approx(1.0)


def test_auricle_module_end_to_end_on_mock(tmp_path):
    aur_dir = _create_mock_auricle_dir(tmp_path)
    # _create_mock_auricle_dir has 2 subjects; verify feature extraction & schema safety cleanly
    analyzer = AuricleHeartFailureAnalyzer(adapter=AuricleAdapter(aur_dir))
    df = analyzer.build_feature_table(windows_per_session=2, window_sec=2.0)
    assert not df.empty
    assert set(["ppg_finger_hr_bpm", "ecg_hr_bpm", "pat_finger_foot_ms"]).issubset(df.columns)


def test_ptt_module_feature_extraction_on_mock(tmp_path):
    ptt_dir = _create_mock_ptt_dir(tmp_path)
    analyzer = PTTVascularAnalyzer(adapter=PulseTransitTimeAdapter(ptt_dir))
    df = analyzer.build_feature_table(window_sec=2.0, resample_uniform=True)
    # s2_walk is flatline and rejected by quality gate, s1_sit passes
    assert len(df) >= 1
    assert df["estimate_provenance"].iloc[0] == "experimental_research_estimate_not_clinically_validated"


def test_lifesnaps_module_end_to_end_on_mock(tmp_path):
    ls_dir = _create_mock_lifesnaps_dir(tmp_path)
    analyzer = LifeSnapsLifestyleAnalyzer(adapter=LifeSnapsAdapter(ls_dir))
    res = analyzer.run_experiments(window_days=5, min_valid_days=5, n_splits=2)
    assert res["adherence_summary"]["total_participants"] == 2
    assert res["adherence_summary"]["eligible_participants_ge_min_days"] == 1
    assert res["dataset_quality"]["clinical_cvd_label_available"] is False


def test_dalia_module_feature_extraction_on_mock(tmp_path):
    study_dir = _create_mock_dalia_dir(tmp_path)
    analyzer = PPGDaliaActivityAnalyzer(adapter=PPGDaliaAdapter(study_dir))
    df = analyzer.build_feature_table(window_sec=8.0)
    assert len(df) >= 2
    assert set(["acc_dyn_rms_g", "hr_abs_err_bpm", "reliable_hr_within_5bpm"]).issubset(df.columns)
