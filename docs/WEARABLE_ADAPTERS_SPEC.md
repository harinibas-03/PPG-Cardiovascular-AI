# Wearable Dataset Adapters Specification (Stage 1)

**Status:** Implemented & Unit-Tested (Read-Only Data Ingestion + Quality Gates)  
**Module Root:** `arohan_ppg_cvd/adapters/`

---

## Core Design Principles

1. **Strict Read-Only Access:** All adapters read files in read-only mode (`pickle.load`, `pd.read_csv`, `np.memmap(..., mode="r")`) and never modify original files under `data/wearable_datasets/`.
2. **Cohort & Participant Separation:** Every adapter inherits from `BaseWearableAdapter` (`arohan_ppg_cvd/adapters/base.py`), enforcing dataset-namespaced `participant_id` keys (`ppg_dalia:S1`, `pulse_transit_time:s1`, `auricle:HC_10`, `lifesnaps:<hash>`) and leakage-free `split_by_subject()` via `GroupShuffleSplit`.
3. **Explicit Clinical Label Scope:** Each adapter attaches `label_scope` and keeps `clinical_cvd_label = None` unless confirmed clinical labels genuinely exist (`Auricle`: `HC` vs `HFC`).
4. **No Model or Dashboard Side Effects:** Existing models (`models/*.joblib`), `PPGFeatureExtractor`, `ArohanPredictor`, and `dashboard/app.py` remain untouched.

---

## Adapter Summary Matrix

| Adapter | File | Native Sampling Rates | Extracted Signals | Metadata & Labels | Quality Gates Handled |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PPGDaliaAdapter`** | `ppg_dalia_adapter.py` | Wrist `BVP` 64 Hz, `ACC` 32 Hz, `EDA`/`TEMP`/`activity` 4 Hz; Chest `ECG`/`ACC`/`EMG`/`EDA`/`Temp`/`Resp` 700 Hz | Wrist & Chest synchronized arrays, optional `target_fs` resampling, aligned 8s/2s windows | `hr_bpm_windows`, `rpeaks_ecg_indices`, `activity_codes` (0–8), `questionnaire` (`age`, `sex`, `height_cm`, `weight_kg`, `skin_type_fitzpatrick`, `sport_level`), `clinical_cvd_label=None` | NaN/Inf check, flatline channel check, multi-rate duration consistency (`fs_aligned`) |
| **`PulseTransitTimeAdapter`** | `ptt_adapter.py` | `500.0 Hz` synchronized CSV + `.hea` (load cells native 80 Hz, temps 10 Hz) | Dual-site multi-wavelength PPG (`pleth_1..6` IR/Red/Green), 3-lead `ecg`, `imu` (`a_x..z`, `g_x..z`), `load_cells` (`lc_1`, `lc_2`), `temperatures` | `ecg_rpeak_indices`, `activity` (`sit`/`walk`/`run`), Omron cuff `bp_sys/dia_start/end`, iHealth `spo2_start/end`, `hr_1/2_start/end`, `demographics`, `clinical_cvd_label=None` | CSV-vs-`.hea` row verification, timestamp delta jitter audit (`dt_med_ms`, `dt_max_ms`), optional `resample_uniform=True`, flatline PPG check |
| **`AuricleAdapter`** | `auricle_adapter.py` | `1000.0 Hz` WFDB `.dat`/`.hea` | Name-indexed `PPG_Finger`, `PPG_Ear`, `ECG`, `Accelerometer_X/Y/Z`, `Respiration_Belt`, `Systolic_BP`, `Diastolic_BP`, `Mean_BP`, `Heart_Rate`, `Cardiac_Output`, `Stroke_Volume`, `SVR`, `Activity_Annotations` | `clinical_hf_label` (`0=HC`, `1=HFC`), sanitized `demographics.csv` (`lvef_pct`, `nyha_class_num`, comorbidities, medications), `get_age_matched_subjects(21, 57)` | Handles all 5 WFDB channel schemas strictly by name + aliases (`HC_6_2`), byte-size check, `-2147483648` WFDB sentinel check, CNAP zero-recalibration fraction, `"NOT FOUND"`/`%` cleaning |
| **`LifeSnapsAdapter`** | `lifesnaps_adapter.py` | Daily (`7,410` rows) & Hourly (`159,508` rows) CSVs + scored surveys | Longitudinal daily/hourly wearables (`bpm`, `resting_hr`, `nremhr`, `rmssd`, `spo2`, `full_sleep_breathing_rate`, `sleep_efficiency`, `steps`, `filteredDemographicVO2Max`, `stress_score`, `scl_avg`) + 14-day rolling z-scores | Coarse demographics (`age_group`, `bmi_numeric_approx`, `gender`), 5 scored psychological surveys (`breq`, `panas`, `personality`, `stai`, `ttm`), `clinical_cvd_label=None` | Masks `0.0` sentinels in `rmssd`/`nremhr`/`full_sleep_breathing_rate`, preserves baseline-relative sleep ratios (`>1.0`), per-column missingness & adherence gating (`passes_adherence_gate`) |

---

## Usage Examples

```python
from arohan_ppg_cvd.adapters import (
    PPGDaliaAdapter,
    PulseTransitTimeAdapter,
    AuricleAdapter,
    LifeSnapsAdapter,
)

# 1. PPG-DaLiA: Load subject S1 and aligned 8s/2s windows
dalia = PPGDaliaAdapter()
s1 = dalia.load_subject("S1")
windows = dalia.extract_windows("S1")

# 2. Pulse Transit Time: Load with uniform 500 Hz timestamp resampling
ptt = PulseTransitTimeAdapter()
rec = ptt.load_record("s10_sit", ppg_channel="pleth_1", resample_uniform=True)

# 3. Auricle: Memory-mapped 60s slice indexed by channel name + age-matched filter
aur = AuricleAdapter()
sess = aur.load_session("HC_10_1/HC_10_1", start_sec=0.0, duration_sec=60.0)
matched_demo = aur.get_age_matched_subjects(min_age=21.0, max_age=57.0)

# 4. LifeSnaps: Daily cleaned table + adherence-gated rolling z-scores
ls = LifeSnapsAdapter()
daily_df, report = ls.load_daily_dataframe(clean_sentinels=True)
features_df = ls.build_longitudinal_features(window_days=14, min_valid_days=7)
```
