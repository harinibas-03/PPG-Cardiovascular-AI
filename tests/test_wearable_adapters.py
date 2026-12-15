"""
Unit Tests & Real-Dataset Smoke Tests for Stage 1 Wearable Dataset Adapters.
Covers PPG-DaLiA, PulseTransitTime, Auricle, and LifeSnaps adapters:
- Format & sampling-rate handling
- Quality gates (NaN, flatline, timestamp jitter, sentinel masking, schema variance)
- Cohort/participant isolation and zero-leakage splitting
- Non-destructive read-only ingestion
"""

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from arohan_ppg_cvd.adapters import (
    PPGDaliaAdapter,
    PulseTransitTimeAdapter,
    AuricleAdapter,
    LifeSnapsAdapter,
)
from arohan_ppg_cvd.adapters.auricle_adapter import WFDB_INT32_NAN


DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "wearable_datasets"


# ==============================================================================
# 1. PPG-DaLiA Tests (Synthetic Fixture + Live Dataset Smoke Test)
# ==============================================================================

def _create_mock_dalia_dir(root: Path) -> Path:
    study = root / "PPG_FieldStudy"
    for sid, age in [("S1", 30), ("S2", 42)]:
        sdir = study / sid
        sdir.mkdir(parents=True, exist_ok=True)
        dur = 16  # seconds
        t_bvp = np.linspace(0, dur, dur * 64, endpoint=False)
        t_ecg = np.linspace(0, dur, dur * 700, endpoint=False)
        payload = {
            "signal": {
                "wrist": {
                    "BVP": np.sin(2 * np.pi * 1.1 * t_bvp)[:, None].astype(np.float32),
                    "ACC": np.random.RandomState(0).randn(dur * 32, 3).astype(np.float32),
                    "EDA": np.linspace(1.0, 2.0, dur * 4)[:, None].astype(np.float32),
                    "TEMP": np.full((dur * 4, 1), 32.5, dtype=np.float32) + np.linspace(0, 0.1, dur * 4)[:, None],
                },
                "chest": {
                    "ECG": np.sin(2 * np.pi * 1.1 * t_ecg)[:, None].astype(np.float32),
                    "ACC": np.random.RandomState(1).randn(dur * 700, 3).astype(np.float32),
                    "EMG": np.random.RandomState(2).randn(dur * 700, 1).astype(np.float32),
                    "EDA": np.linspace(1.0, 1.5, dur * 700)[:, None].astype(np.float32),
                    "Temp": np.linspace(34.0, 34.2, dur * 700)[:, None].astype(np.float32),
                    "Resp": np.sin(2 * np.pi * 0.25 * t_ecg)[:, None].astype(np.float32),
                },
            },
            "activity": np.ones((dur * 4, 1), dtype=np.int32),
            "label": np.full(5, 66.0, dtype=np.float32),
            "rpeaks": np.arange(350, dur * 700, 636, dtype=np.int64),
            "questionnaire": {"AGE": age, "Gender": "m", "HEIGHT": 175.0, "WEIGHT": 72.0, "SKIN": 3, "SPORT": 4},
            "subject": sid,
        }
        if sid == "S2":
            # Inject NaN in BVP to test quality gate detection
            payload["signal"]["wrist"]["BVP"][10, 0] = np.nan
        with open(sdir / f"{sid}.pkl", "wb") as f:
            pickle.dump(payload, f)
    return study


def test_ppg_dalia_adapter_load_windows_and_quality_gate(tmp_path):
    study_dir = _create_mock_dalia_dir(tmp_path)
    adapter = PPGDaliaAdapter(study_dir)
    assert adapter.list_subjects() == ["S1", "S2"]

    rec1 = adapter.load_subject("S1")
    assert rec1["participant_id"] == "ppg_dalia:S1"
    assert rec1["label_scope"] == "heart_rate_and_activity_only"
    assert rec1["clinical_cvd_label"] is None
    assert rec1["sampling_rates"]["wrist_bvp"] == 64.0
    assert rec1["sampling_rates"]["chest_ecg"] == 700.0
    assert rec1["quality_report"]["acceptable"] is True

    # Test resampling mode
    rec1_rs = adapter.load_subject("S1", target_fs=100.0)
    assert rec1_rs["sampling_rates"]["wrist_bvp"] == 100.0
    assert len(rec1_rs["signals"]["wrist_bvp"]) == 1600
    assert len(rec1_rs["signals"]["chest_ecg"]) == 1600

    # Test 8s/2s window extraction
    wins = adapter.extract_windows("S1", window_sec=8.0, stride_sec=2.0)
    assert len(wins) == 5
    assert wins[0]["wrist_bvp"].shape == (512,)
    assert wins[0]["wrist_acc"].shape == (256, 3)
    assert wins[0]["activity_name"] == "sitting"

    # Test NaN quality gate rejection on S2
    rec2 = adapter.load_subject("S2")
    assert rec2["quality_report"]["total_nan_or_inf"] == 1
    assert rec2["quality_report"]["acceptable"] is False


# ==============================================================================
# 2. Pulse Transit Time PPG Tests
# ==============================================================================

def _create_mock_ptt_dir(root: Path) -> Path:
    ptt = root / "PulseTransitTime"
    csv_dir = ptt / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    (ptt / "RECORDS").write_text("s1_sit\ns2_walk\n", encoding="utf-8")

    info = pd.DataFrame([
        {
            "record": "s1_sit", "activity": "sit", "gender": "male", "height": 175, "weight": 70, "age": 25,
            "bp_sys_start": 118, "bp_sys_end": 120, "bp_dia_start": 74, "bp_dia_end": 75,
            "hr_1_start": 68, "hr_1_end": 69, "hr_2_start": 68, "hr_2_end": 69, "spo2_start": 98, "spo2_end": 98,
        },
        {
            "record": "s2_walk", "activity": "walk", "gender": "female", "height": 162, "weight": 58, "age": 32,
            "bp_sys_start": 110, "bp_sys_end": 114, "bp_dia_start": 70, "bp_dia_end": 72,
            "hr_1_start": 80, "hr_1_end": 85, "hr_2_start": 80, "hr_2_end": 85, "spo2_start": 97, "spo2_end": 98,
        },
    ])
    info.to_csv(csv_dir / "subjects_info.csv", index=False)

    n = 1000  # 2 seconds @ 500 Hz
    base_ts = pd.date_range("2021-01-01 10:00:00", periods=n, freq="2ms")
    # Introduce a 12ms timestamp gap around index 500 in s1_sit
    ts_s1 = list(base_ts)
    for k in range(500, n):
        ts_s1[k] = ts_s1[k] + pd.Timedelta(milliseconds=10)

    t = np.linspace(0, 2.0, n, endpoint=False)
    for rec, ts_list, flat in [("s1_sit", ts_s1, False), ("s2_walk", base_ts, True)]:
        (ptt / f"{rec}.hea").write_text(f"{rec} 18 500 {n}\n", encoding="utf-8")
        peaks = np.zeros(n, dtype=int)
        peaks[200] = 1
        peaks[700] = 1
        pleth_val = np.zeros(n) if flat else np.sin(2 * np.pi * 1.2 * t) * 100.0 + 50000.0
        df = pd.DataFrame({
            "time": [x.strftime("%Y-%m-%d %H:%M:%S.%f") for x in ts_list],
            "ecg": np.sin(2 * np.pi * 1.2 * t) * 50.0,
            "peaks": peaks,
            "pleth_1": pleth_val,
            "pleth_2": pleth_val * 0.9,
            "pleth_3": pleth_val * 0.8,
            "pleth_4": pleth_val * 1.05,
            "pleth_5": pleth_val * 0.95,
            "pleth_6": pleth_val * 0.85,
            "lc_1": np.linspace(100, 110, n),
            "lc_2": np.linspace(200, 210, n),
            "temp_1": np.full(n, 33.0),
            "temp_2": np.full(n, 34.0),
            "temp_3": np.full(n, 32.0),
            "a_x": np.random.RandomState(0).randn(n),
            "a_y": np.random.RandomState(1).randn(n),
            "a_z": np.random.RandomState(2).randn(n),
            "g_x": np.random.RandomState(3).randn(n),
            "g_y": np.random.RandomState(4).randn(n),
            "g_z": np.random.RandomState(5).randn(n),
        })
        df.to_csv(csv_dir / f"{rec}.csv", index=False)
    return ptt


def test_ptt_adapter_jitter_resampling_and_flatline_gate(tmp_path):
    ptt_dir = _create_mock_ptt_dir(tmp_path)
    adapter = PulseTransitTimeAdapter(ptt_dir)
    assert adapter.list_records() == ["s1_sit", "s2_walk"]

    rec1 = adapter.load_record("s1_sit", ppg_channel="pleth_1", resample_uniform=False)
    assert rec1["participant_id"] == "pulse_transit_time:s1"
    assert rec1["clinical_cvd_label"] is None
    assert rec1["quality_report"]["hea_row_match"] is True
    assert rec1["quality_report"]["dt_max_ms"] >= 11.9
    assert rec1["quality_report"]["jitter_samples"] >= 1
    assert rec1["quality_report"]["acceptable"] is True

    # Resample uniformly onto exact 500 Hz grid
    rec1_u = adapter.load_record("s1_sit", ppg_channel="all", resample_uniform=True)
    assert rec1_u["signal"].shape[1] == 6
    assert rec1_u["quality_report"]["resampled_uniform"] is True
    assert len(rec1_u["ecg_rpeak_indices"]) == 2
    assert np.allclose(np.diff(rec1_u["time_sec"]), 0.002, atol=1e-6)

    # Flatline check on s2_walk
    rec2 = adapter.load_record("s2_walk")
    assert len(rec2["quality_report"]["flatline_ppg_channels"]) == 6
    assert rec2["quality_report"]["acceptable"] is False


# ==============================================================================
# 3. Auricle Tests (WFDB Header Parsing, 5-Schema Name Resolution, Demographics)
# ==============================================================================

def _create_mock_auricle_dir(root: Path) -> Path:
    aur = root / "Auricle"
    data_dir = aur / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (aur / "activity_labels.csv").write_text("activity_number,activity_name\n0,rest\n9,not_applicable\n", encoding="utf-8")
    (aur / "RECORDS").write_text("HC_1_1/HC_1_1\nHFC_6_2/HFC_6_2\n", encoding="utf-8")

    demo = pd.DataFrame([
        {
            "ID": "HC_1", "Cohort": "HC", "Participant": 1, "Age": 24, "Gender": "male",
            "Height (cm)": 178, "Weight (kg)": 74,
            "Previous Myocardial Infarction": "NOT FOUND", "Previous Hypertension": "NOT FOUND",
            "Previous Diabetes Mellitus": "NOT FOUND", "Previous Atrial Fibrillation": "NOT FOUND",
            "Implantable Cardioverter Defibrillator": "NOT FOUND", "Cardiac Resynchronisation Therapy": "NOT FOUND",
            "Heart Failure Aetiology": "NOT FOUND", "LV ejection fraction": "NOT FOUND", "NYHA Class": "NOT FOUND",
        },
        {
            "ID": "HFC_6", "Cohort": "HFC", "Participant": 6, "Age": 52, "Gender": "female",
            "Height (cm)": 165, "Weight (kg)": 68,
            "Previous Myocardial Infarction": "present", "Previous Hypertension": "absent",
            "Previous Diabetes Mellitus": "absent", "Previous Atrial Fibrillation": "present",
            "Implantable Cardioverter Defibrillator": "absent", "Cardiac Resynchronisation Therapy": "absent",
            "Heart Failure Aetiology": "Ischaemic heart disease", "LV ejection fraction": "32.00%", "NYHA Class": "2",
        },
    ])
    demo.to_csv(aur / "demographics.csv", index=False)

    n_samp = 2000  # 2 seconds @ 1000 Hz
    # Schema without SVR/Activity_Annotations (like HC_1_1)
    s1_dir = data_dir / "HC_1_1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    ch1 = [
        ("ECG", 1000.0, 0),
        ("PPG_Finger", 1000.0, 100),
        ("PPG_Ear", 1000.0, 0),
        ("Systolic_BP", 100.0, 0),
    ]
    hea1 = [f"HC_1_1 {len(ch1)} 1000 {n_samp}"]
    for cname, g, b in ch1:
        hea1.append(f"HC_1_1.dat 32 {g}({b})/mV 32 0 0 0 0 {cname}")
    (s1_dir / "HC_1_1.hea").write_text("\n".join(hea1) + "\n", encoding="utf-8")

    arr1 = np.zeros((n_samp, len(ch1)), dtype="<i4")
    t = np.linspace(0, 2.0, n_samp, endpoint=False)
    arr1[:, 0] = (np.sin(2 * np.pi * 1.1 * t) * 500).astype("<i4")
    arr1[:, 1] = (100 + np.sin(2 * np.pi * 1.1 * t) * 1000).astype("<i4")
    arr1[:, 2] = (np.sin(2 * np.pi * 1.1 * t) * 300).astype("<i4")
    arr1[:, 3] = 12000  # 120 mmHg
    arr1[:200, 3] = 0   # 10% CNAP calibration zero pause
    # Inject 1 WFDB sentinel in PPG_Ear
    arr1[50, 2] = WFDB_INT32_NAN
    arr1.tofile(s1_dir / "HC_1_1.dat")

    # Schema with duplicate aliases & baseline == -2147483648 (like HC_6_2)
    s2_dir = data_dir / "HFC_6_2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    ch2 = [
        ("Accelerometer_Z", 1000.0, -2147483648),
        ("Finger", 1000.0, 0),
        ("ECG", 1000.0, 0),
        ("SBP", 100.0, 0),
    ]
    hea2 = [f"HFC_6_2 {len(ch2)} 1000 {n_samp}"]
    for cname, g, b in ch2:
        hea2.append(f"HFC_6_2.dat 32 {g}({b})/mV 32 0 0 0 0 {cname}")
    (s2_dir / "HFC_6_2.hea").write_text("\n".join(hea2) + "\n", encoding="utf-8")
    arr2 = np.zeros((n_samp, len(ch2)), dtype="<i4")
    arr2[:, 0] = np.linspace(-2147483648, -2147482648, n_samp, dtype="<i4")
    arr2[:, 1] = (np.sin(2 * np.pi * 1.3 * t) * 800).astype("<i4")
    arr2[:, 2] = (np.sin(2 * np.pi * 1.3 * t) * 600).astype("<i4")
    arr2[:, 3] = 13500
    arr2.tofile(s2_dir / "HFC_6_2.dat")
    return aur


def test_auricle_adapter_schemas_scaling_and_demographics(tmp_path):
    aur_dir = _create_mock_auricle_dir(tmp_path)
    adapter = AuricleAdapter(aur_dir)
    assert adapter.list_sessions() == ["HC_1_1/HC_1_1", "HFC_6_2/HFC_6_2"]

    demo = adapter.load_demographics()
    assert pd.isna(demo.loc[demo["local_subject_id"] == "HC_1", "lvef_pct"].iloc[0])
    assert demo.loc[demo["local_subject_id"] == "HFC_6", "lvef_pct"].iloc[0] == pytest.approx(32.0)
    assert demo.loc[demo["local_subject_id"] == "HFC_6", "binary_hf_label"].iloc[0] == 1

    matched = adapter.get_age_matched_subjects(min_age=21, max_age=57)
    assert len(matched) == 2

    # Test HC_1_1 decoding, sentinel masking, missing channel logging, and CNAP zero fraction
    s1 = adapter.load_session("HC_1_1/HC_1_1", duration_sec=2.0)
    assert s1["participant_id"] == "auricle:HC_1"
    assert s1["clinical_hf_label"] == 0
    assert np.isnan(s1["signals"]["PPG_Ear"][50])
    assert s1["quality_report"]["sentinel_counts"]["PPG_Ear"] == 1
    assert s1["quality_report"]["cnap_recalibration_zero_fractions"]["Systolic_BP"] == pytest.approx(0.1)
    assert "SVR" in s1["quality_report"]["missing_requested_channels"]

    # Test HFC_6_2 alias resolution (Finger -> PPG_Finger, SBP -> Systolic_BP)
    # and ensure baseline == -2147483648 does NOT corrupt Accelerometer_Z into NaN
    s2 = adapter.load_session("HFC_6_2/HFC_6_2", channels=["PPG_Finger", "ECG", "Systolic_BP", "Accelerometer_Z"])
    assert s2["clinical_hf_label"] == 1
    assert "PPG_Finger" in s2["signals"]
    assert "Systolic_BP" in s2["signals"]
    assert not np.isnan(s2["signals"]["Accelerometer_Z"]).any()
    assert s2["signals"]["Systolic_BP"][0] == pytest.approx(135.0)


# ==============================================================================
# 4. LifeSnaps Tests + Cross-Dataset Cohort Isolation
# ==============================================================================

def _create_mock_lifesnaps_dir(root: Path) -> Path:
    ls = root / "LifeSnaps" / "rais_anonymized"
    csv_dir = ls / "csv_rais_anonymized"
    surv_dir = ls / "scored_surveys"
    csv_dir.mkdir(parents=True, exist_ok=True)
    surv_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2021-05-01", periods=10, freq="D").strftime("%Y-%m-%d")
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "id": "u001", "date": d, "bpm": 70.0 + i, "resting_hr": 60.0 + (i % 3),
            "nremhr": 0.0 if i == 0 else 56.0, "rmssd": 0.0 if i < 2 else 38.0 + i,
            "spo2": np.nan, "full_sleep_breathing_rate": 0.0 if i == 3 else 15.2,
            "stress_score": 72.0, "scl_avg": np.nan,
            "sleep_duration": 25_200_000.0, "sleep_efficiency": 90.0,
            "sleep_deep_ratio": 1.25, "sleep_rem_ratio": 1.40,
            "steps": 8000 + i * 100, "filteredDemographicVO2Max": 45.0,
            "age": "<30", "gender": "male", "bmi": "<19",
        })
    for i, d in enumerate(dates[:3]):
        rows.append({
            "id": "u002", "date": d, "bpm": np.nan, "resting_hr": np.nan,
            "nremhr": np.nan, "rmssd": np.nan, "spo2": np.nan,
            "full_sleep_breathing_rate": np.nan, "stress_score": np.nan, "scl_avg": np.nan,
            "sleep_duration": np.nan, "sleep_efficiency": np.nan,
            "sleep_deep_ratio": np.nan, "sleep_rem_ratio": np.nan,
            "steps": 1200, "filteredDemographicVO2Max": np.nan,
            "age": ">=30", "gender": "female", "bmi": ">=30",
        })
    pd.DataFrame(rows).to_csv(csv_dir / "daily_fitbit_sema_df_unprocessed.csv", index=False)
    pd.DataFrame(rows[:4]).to_csv(csv_dir / "hourly_fitbit_sema_df_unprocessed.csv", index=False)
    pd.DataFrame([{"user_id": "u001", "stai_stress": 38}]).to_csv(surv_dir / "stai.csv", index=False)
    return ls


def test_lifesnaps_adapter_sentinels_adherence_and_isolation(tmp_path):
    ls_dir = _create_mock_lifesnaps_dir(tmp_path)
    adapter = LifeSnapsAdapter(ls_dir)

    daily, qrep = adapter.load_daily_dataframe(clean_sentinels=True)
    assert qrep["n_participants"] == 2
    assert qrep["zero_sentinels_masked"]["rmssd"] == 2
    assert qrep["zero_sentinels_masked"]["nremhr"] == 1
    assert qrep["zero_sentinels_masked"]["full_sleep_breathing_rate"] == 1
    assert qrep["clinical_cvd_label_available"] is False
    assert daily.loc[0, "bmi_numeric_approx"] == pytest.approx(18.5)
    assert daily.loc[0, "sleep_duration_hours"] == pytest.approx(7.0)

    adherence = adapter.get_participant_adherence(min_valid_hr_days=5)
    u1_pass = adherence.loc[adherence["local_subject_id"] == "u001", "passes_adherence_gate"].iloc[0]
    u2_pass = adherence.loc[adherence["local_subject_id"] == "u002", "passes_adherence_gate"].iloc[0]
    assert bool(u1_pass) is True
    assert bool(u2_pass) is False

    feat_df = adapter.build_longitudinal_features(window_days=5, min_valid_days=5)
    assert "resting_hr_zscore_5d" in feat_df.columns
    assert feat_df["clinical_cvd_label"].isna().all()

    surveys = adapter.load_scored_surveys()
    assert "stai" in surveys and surveys["stai"]["participant_id"].iloc[0] == "lifesnaps:u001"

    # Subject-grouped split guarantees zero patient overlap
    tr, te = adapter.split_by_subject(feat_df, test_size=0.5, random_state=42)
    assert set(tr["participant_id"]).isdisjoint(set(te["participant_id"]))


def test_cross_dataset_namespace_isolation():
    assert PPGDaliaAdapter.format_participant_id("1") != AuricleAdapter.format_participant_id("1")
    assert PulseTransitTimeAdapter.format_participant_id("s1") != LifeSnapsAdapter.format_participant_id("s1")


# ==============================================================================
# 5. Live Downloaded Dataset Smoke Tests (Skipped if external files absent)
# ==============================================================================

@pytest.mark.skipif(not (DATA_ROOT / "PPG-DaLiA" / "PPG_FieldStudy" / "S1" / "S1.pkl").is_file(), reason="PPG-DaLiA not on disk")
def test_live_ppg_dalia_read_only():
    adapter = PPGDaliaAdapter()
    assert len(adapter.list_subjects()) == 15
    rec = adapter.load_subject("S1")
    assert rec["quality_report"]["acceptable"] is True
    assert rec["sampling_rates"]["wrist_bvp"] == 64.0


@pytest.mark.skipif(not (DATA_ROOT / "PulseTransitTime" / "csv" / "s10_sit.csv").is_file(), reason="PTT dataset not on disk")
def test_live_ptt_read_only():
    adapter = PulseTransitTimeAdapter()
    assert len(adapter.list_records()) == 66
    rec = adapter.load_record("s10_sit", ppg_channel="pleth_1")
    assert rec["sampling_rate"] == 500.0
    assert rec["quality_report"]["acceptable"] is True


@pytest.mark.skipif(not (DATA_ROOT / "Auricle" / "data" / "HC_10_1" / "HC_10_1.hea").is_file(), reason="Auricle not on disk")
def test_live_auricle_read_only():
    adapter = AuricleAdapter()
    assert len(adapter.list_sessions()) == 107
    demo = adapter.load_demographics()
    assert len(demo) == 70
    # Test reading bounded 5-second slices from both standard (HC_10_1) & alias (HC_6_2) schemas
    s1 = adapter.load_session("HC_10_1/HC_10_1", start_sec=10.0, duration_sec=5.0)
    s2 = adapter.load_session("HC_6_2/HC_6_2", start_sec=10.0, duration_sec=5.0)
    assert s1["quality_report"]["acceptable"] is True
    assert s2["quality_report"]["acceptable"] is True


@pytest.mark.skipif(not (DATA_ROOT / "LifeSnaps" / "rais_anonymized" / "csv_rais_anonymized" / "daily_fitbit_sema_df_unprocessed.csv").is_file(), reason="LifeSnaps not on disk")
def test_live_lifesnaps_read_only():
    adapter = LifeSnapsAdapter()
    daily, rep = adapter.load_daily_dataframe(clean_sentinels=True)
    assert rep["n_participants"] == 71
    assert rep["rows"] == 7410
    assert rep["clinical_cvd_label_available"] is False
