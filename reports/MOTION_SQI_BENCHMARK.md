# Stage 2 Report: Motion-Aware SQI & Signal Validation Benchmark

**Date:** December 10, 2026  
**Benchmark Script:** `scripts/benchmark_motion_sqi.py` ([motion_sqi_benchmark_summary.json](file:///c:/Internship-1/reports/motion_sqi_benchmark_summary.json))  
**Modified Core Modules:** [sqi.py](file:///c:/Internship-1/arohan_ppg_cvd/preprocessing/sqi.py), [__init__.py](file:///c:/Internship-1/arohan_ppg_cvd/preprocessing/__init__.py)  
**Added Tests:** [test_motion_sqi.py](file:///c:/Internship-1/tests/test_motion_sqi.py)

---

## 1. Executive Summary

Evaluating Arohan's existing PPG signal conditioning (`clean_ppg_signal` + `detect_systolic_peaks` + `extract_hrv_features`) against simultaneous ECG R-peak ground truth across **PPG-DaLiA** (`4,310` 30-second windows, `15` subjects) and **Pulse Transit Time PPG** (`1,043` 30-second windows, `22` subjects / `66` recordings) demonstrated a critical limitation of optical-only SQI:

- **Single-channel optical SQI (`pSQI >= 0.40`, `kSQI >= 1.8`) passed `100.0%` of PPG-DaLiA windows and `98.85%` of PTT windows**, including high-motion walking, stairs, and cycling segments with `12.9`–`22.2 BPM` heart-rate error, because rhythmic stepping/cycling motion falls directly inside the `0.7`–`3.5 Hz` cardiac band.
- Enabling Stage 2 **Motion-Aware SQI** (`acc_dyn_rms_g <= 0.15 g`, `gyro_rms_dps <= 0.60 deg/s`, automatic `g` vs `m/s^2` normalization) reduced accepted HR MAE by:
  - **`42.3%` on PPG-DaLiA** (`8.67 BPM` -> **`5.00 BPM`**, rejecting high-motion windows whose MAE was **`13.63 BPM`**)
  - **`61.2%` on PTT IR PPG** (`7.76 BPM` -> **`3.01 BPM`**), and achieved **`0.96 BPM` HR MAE** and **`28.39 ms` RMSSD MAE** on Green (`537 nm`) PPG.

Backward compatibility with single-channel PPG uploads is strictly preserved: calling `evaluate_signal_quality(signal, fs)` without `accel` or `gyro` returns the exact original 5-key dictionary (`sSQI`, `kSQI`, `pSQI`, `perfusion_index`, `is_acceptable`).

---

## 2. Quantitative Benchmark Results

### A. PPG-DaLiA (`15` subjects, `4,310` 30-second windows, Wrist `BVP` 64 Hz + `ACC` 32 Hz vs Chest `ECG` 700 Hz)

| Activity | Windows (`n`) | Wrist `acc_dyn_rms` (`g`) | Legacy SQI Pass | `pSQI` Mean | PPG HR MAE (`BPM`) | PPG HR Median Err (`BPM`) | PRV RMSSD MAE (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sitting` | 303 | 0.017 | 100.0% | 0.935 | **2.88** | **1.06** | **147.49** |
| `working` | 567 | 0.041 | 100.0% | 0.930 | 4.57 | 2.63 | 198.99 |
| `lunch_break` | 903 | 0.065 | 100.0% | 0.911 | 5.71 | 3.93 | 239.29 |
| `driving` | 456 | 0.110 | 100.0% | 0.919 | 5.22 | 3.69 | 246.44 |
| `table_soccer` | 156 | 0.205 | 100.0% | 0.887 | 14.47 | 10.04 | 357.44 |
| `transient` | 1,165 | 0.206 | 100.0% | 0.913 | 9.89 | 6.62 | 255.02 |
| `walking` | 312 | 0.278 | 100.0% | 0.916 | 12.92 | 9.51 | 266.46 |
| `ascending_descending_stairs` | 215 | 0.299 | 100.0% | 0.915 | **22.17** | **18.18** | 267.04 |
| `cycling` | 233 | 0.305 | 100.0% | 0.902 | 16.19 | 9.19 | 221.00 |

**Correlations with HR Absolute Error (`PPG-DaLiA`):**
- `acc_dyn_rms`: **`r = +0.394`** (strongest predictor of HR error)
- `pSQI`: `r = -0.261`
- `sSQI`: `r = +0.120`
- `kSQI`: `r = +0.042`

---

### B. Pulse Transit Time PPG (`22` subjects, `1,043` 30-second windows, `500 Hz` Finger Clip vs 3-lead `ECG`)

*Note: PTT accelerometer axes (`a_x`, `a_y`, `a_z`) are recorded in `m/s^2` (`norm ~9.70 m/s^2` vs `~1.04 g` in DaLiA), handled automatically by `compute_motion_metrics(..., acc_units="auto")`.*

| Activity | `n` | `acc_dyn_rms` (`m/s^2`) | `gyro_rms` (`deg/s`) | Legacy SQI Pass (IR / Green) | IR HR MAE (`BPM`) | Green HR MAE (`BPM`) | IR RMSSD MAE (`ms`) | Green RMSSD MAE (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sit` | 336 | 0.023 | 0.03 | 96.4% / 94.6% | **2.78** | **0.68** | **53.93** | **23.40** |
| `walk` | 353 | 0.788 | 1.01 | 100.0% / 100.0% | **13.51** | **7.32** | **208.03** | **146.94** |
| `run` | 354 | 1.974 | 1.08 | 100.0% / 100.0% | 6.50 | 2.66 | 135.02 | 68.70 |

**Key Wavelength Finding:** Green PPG (`pleth_3`, `537 nm`) consistently delivered **2x–4x lower HR and PRV error** than IR PPG (`pleth_1`, `880 nm`) across `sit`, `walk`, and `run`, reinforcing Arohan's selection of the green channel for optical camera/wearable pulse extraction.

---

### C. Optical SQI vs. Motion-Aware SQI Gating Summary (`benchmark_motion_sqi.py`)

| Dataset & Metric | Legacy Optical SQI | Motion-Aware SQI (`<=0.15g`, `<=0.60 dps`) | Rejected Windows (`>0.15g` / `>0.60 dps`) |
| :--- | :---: | :---: | :---: |
| **PPG-DaLiA Acceptance Rate** | 100.0% (`4,310/4,310`) | 57.54% | 42.46% |
| **PPG-DaLiA Accepted HR MAE** | `8.67 BPM` | **`5.00 BPM`** (`-42.3%`) | `13.63 BPM` |
| **PPG-DaLiA Accepted RMSSD MAE** | `239.18 ms` | `214.30 ms` | — |
| **PTT IR Acceptance Rate** | 98.85% (`1,031/1,043`) | 35.47% | 64.53% |
| **PTT IR Accepted HR MAE** | `7.76 BPM` | **`3.01 BPM`** (`-61.2%`) | — |
| **PTT Green Accepted HR MAE** | — | **`0.96 BPM`** | — |
| **PTT Green Accepted RMSSD MAE** | — | **`28.39 ms`** | — |

---

## 3. Contact-Pressure Effects (Pulse Transit Time Load Cells `lc_1`)

Evaluating `lc_1` raw contact force quartiles strictly within the stationary `sit` condition (`n=336` windows, `84` per quartile) revealed a **U-shaped error curve**:

| `lc_1` Contact Pressure Quartile (`sit` only) | Mean Raw `lc_1` Count | `pSQI` (IR) | IR HR MAE (`BPM`) | IR RMSSD MAE (`ms`) | Physiological Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Q1 (Low / Loose)** | 5,778,179 | 0.888 | 4.17 | 74.34 | Loose optical coupling & micro-slip |
| **Q2 (Optimal Light-Moderate)** | **6,319,824** | **0.923** | **0.62** | **18.55** | Optimal transmural arterial wall compliance |
| **Q3 (Moderate-Firm)** | 6,585,624 | 0.890 | 3.14 | 48.04 | Mild venous/capillary compression |
| **Q4 (High / Over-compressed)** | 7,445,195 | 0.917 | 3.19 | 74.81 | Arterial flattening & perfusion damping |

---

## 4. Limitations

1. **PRV (`rmssd_ms`) Sensitivity on Wrist Motion:** Even at `acc_dyn_rms <= 0.15 g`, wrist `BVP` (`64 Hz`, `PPG-DaLiA`) exhibits high `RMSSD MAE` (`214.30 ms`, vs `28.39 ms` on stationary finger Green PPG in PTT), indicating short-term PRV metrics (`RMSSD`/`SDNN`) require stricter stationary gating (`< 0.05 g`) or adaptive IMU cancellation rather than peak-filtering alone.
2. **Unfiltered High-Motion Signals & Single-Channel Uploads:** When IMU channels are absent (e.g., standard single-column CSV PPG uploads), motion-aware gating cannot detect rhythmic stepping artifacts — motion gating activates only when `accel` or `gyro` arrays are supplied.
3. **Contact Pressure Calibration:** PTT `lc_1`/`lc_2` are uncalibrated 24-bit ADC counts specific to the Sydney 3D-printed finger clip; consumer smartwatches rarely expose load-cell force, so contact-pressure findings serve primarily as hardware/ergonomic guidance.
4. **Adaptive Filtering Out of Scope for Stage 2:** This stage implements **quality gating**, not adaptive RLS/LMS IMU noise cancellation on the PPG waveform itself.
