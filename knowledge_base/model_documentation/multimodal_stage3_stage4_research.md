# Arohan Multimodal Stage 3 & Stage 4 Architecture, Gated Late Fusion & Cohort Evidence

## 1. Parallel Preservation Architecture (Baseline vs. Multimodal Research Assessment)

Arohan strictly separates its preserved clinical baseline model from the optional Stage 4 multimodal research extension:
- **Preserved Original Clinical PPG Model (`models/clinical_cvd_model.joblib`):** Remains unmodified and un-retrained. `ArohanPredictor` continues to consume only the 75 optical PPG physiological features and 32-D waveform embedding from single-channel PPG recordings. Multimodal fusion never overwrites, alters, or suppresses the original baseline PPG prediction (`original_ppg_baseline`).
- **Separate Stage 4 Multimodal Research Assessment (`GatedMultimodalFusionEngine`):** Generates an independent optional research score combining quality-passing wearable modalities (`ppg`, `ecg`, `imu`, `sleep`, `vitals`) alongside isolated Stage 3 cohort insights. Single-channel PPG uploads remain 100% backward compatible, with missing modalities recorded explicitly as `unavailable` rather than fabricated or filled with synthetic defaults.

## 2. Quality-Aware Gated Late Fusion & Missing-Modality Handling

`GatedMultimodalFusionEngine` assigns prior modality weights (`PPG: 0.40`, `ECG: 0.25`, `Sleep: 0.15`, `IMU: 0.10`, `Vitals: 0.10`) modulated by continuous modality quality gates in `[0.0, 1.0]`:
- **Unavailable Modalities (`available=False`):** Receive an effective weight of `0.0`, are excluded from the fusion denominator, and trigger an explicit missing-data note confirming no placeholder values were fabricated.
- **Signal Quality & Motion Gating (`GATED_OUT_LOW_QUALITY`, `MOTION_ATTENUATED`):** Optical PPG segments failing SQI (`pSQI`/`kSQI`) receive `0.0` weight so corrupted waveforms cannot distort the multimodal score. When simultaneous IMU accelerometer/gyroscope telemetry is present, high dynamic movement (`acc_dyn_rms_g`) attenuates optical PPG reliability proportionally (`ppg_effective_quality = optical_sqi * motion_sqi_score`).
- **Dynamic Renormalization:** Weights over quality-passing modalities are renormalized to sum to `1.0`. If all supplied modalities fail quality gating or are unavailable, the engine refuses to fabricate a score and returns `insufficient_valid_modalities`.
- **Origin & Provenance Separation:** Every modality carries `ModalityProvenance` recording `value_origin` (`measured`, `measured_cuff`, `measured_cnap`, `experimental_estimate`, `synthetic`, `external_supplied`, `unavailable`, `invalid`), `source_dataset`, `timestamp_iso`, `sampling_rate_hz`, `unit`, and `quality_score`. Crucially, uncalibrated PTT/PAT blood pressure (`value_origin="experimental_estimate"`) is strictly excluded from clinical vitals fusion (`weight = 0.0`) so unvalidated cuffless estimates never mimic cuff-measured blood pressure.

## 3. Cohort-Isolated Stage 3 Research Findings & Limitations

Stage 3 modules remain strictly cohort-isolated (`cohort_isolated=True`): participants from Auricle, Pulse Transit Time, LifeSnaps, and PPG-DaLiA are never pooled into a single cross-cohort training set.

### 3.1 Auricle Heart Failure vs. Healthy Multimodal Research (PhysioNet Auricle v1.0.0)
- **Cohort & Confounding:** `N=70` subjects (`42` Healthy Controls mean age `27.4` yrs; `28` Heart Failure Cohort mean age `51.2` yrs; `856` windows). `12/28` HFC subjects had prior atrial fibrillation and medication differences.
- **Subject-Grouped Classification Results:** Majority baseline `AUROC = 0.5000`; Demographics-only confounder control `AUROC = 0.8563`; Non-invasive Finger+Ear PPG-only `AUROC = 0.9906`; Multimodal Physiology (`PPG + ECG + PAT + SCG + Respiration`) `AUROC = 0.9847`; Age/Sex-Residualized Multimodal `AUROC = 0.9915`; Overlapping Age `21-57` subset (`N=54`): Multimodal `AUROC = 0.9746` vs Demographics-only `AUROC = 0.8092`.
- **Limitations:** Small research sample (`N=70`), residual medication/AFib confounding, and not a validated clinical heart-failure diagnostic classifier.

### 3.2 Pulse Transit Time Vascular Timing & Experimental BP (Pulse Transit Time v1.1.0)
- **Correlations at Rest (`N=22`, `336` sit windows):** Inverse PAT-BP physiological association holds (`pat_ir_foot_ms` vs DBP `r = -0.562`, vs SBP `r = -0.449`; load-cell clip contact force vs `pat_grn_foot_ms` `r = -0.401`).
- **Cross-Subject Uncalibrated BP Limits (`GroupKFold`):** For resting SBP, vascular Random Forest achieved subject `MAE = 8.967 mmHg` (`R^2 = -0.1702`, `r = -0.0472`, Bland-Altman `LoA +/- 23.64 mmHg`) compared to the population mean baseline (`MAE = 8.518 mmHg`). For DBP, vascular RF achieved `MAE = 5.290 mmHg` (`R^2 = +0.0820`, `r = +0.3575`).
- **Limitations:** Cross-subject uncalibrated cuffless BP from short-finger PAT/PPG fails AAMI clinical accuracy thresholds and requires individual cuff calibration. Within Arohan, PTT BP outputs remain strictly labeled `experimental_estimate`.

### 3.3 LifeSnaps Longitudinal Sleep, Activity & Wellness Patterns
- **Missingness & Zero-Sentinel Masking (`N=71`, `7,410` daily rows):** Fitbit exports zero-value placeholders in `rmssd` (`30` rows), `nremhr` (`31` rows), and breathing rate (`78` rows) that must be masked before modeling. Only `66/71` subjects met the `>= 14` valid HR days adherence gate (`median 71.8%` adherence), while `spo2` (`82.86%` missing) and `stress_score` (`74.68%` missing) showed high missingness.
- **Longitudinal Findings:** Next-day resting HR Ridge (`MAE = 1.007 BPM`, `R^2 = 0.9691`) closely tracks day-to-day persistence (`1.009 BPM`); next-day high stress (`>= 75`) RF achieved subject `AUROC = 0.6214` (window `0.6897`). K-Means (`k=3`) separated active balanced (`RHR 61.35 BPM`, `RMSSD 52.29 ms`), elevated-RHR/lower-HRV (`RHR 70.66 BPM`, `RMSSD 28.23 ms`), and lower sleep-efficiency (`53.6%`) wellness profiles.
- **Limitations:** No clinical cardiovascular disease labels and no raw optical PPG waveforms; outputs describe longitudinal lifestyle wellness only, never CVD diagnoses.

### 3.4 PPG-DaLiA Motion-Aware SQI & ECG-Benchmarked Reliability (`N=15`, `4,310` windows)
- **Motion Degradation Curve:** Resting `<0.03g` wrist PPG matched `700 Hz` ECG within `5 BPM` on `86.5%` of windows (`HR MAE = 2.48 BPM`, `RMSSD MAE = 147.78 ms`), degrading to `34.0%` (`12.56 BPM`) in moderate motion (`0.15-0.25g`) and `26.7%` (`14.62 BPM`, `RMSSD MAE = 273.67 ms`) in vigorous motion (`>=0.25g`).
- **15-Fold LOSO Benchmarking:** Motion-aware SQI improved HR reliability classification (`|HR_err| <= 5 BPM`) from optical-only `AUROC = 0.7150` to `0.7617`, and reduced HR error regression MAE from `6.840` to `6.473 BPM`. Adding wrist physiology (`BVP + EDA + TEMP`) improved 8-class activity recognition from `62.73%` (`ACC-only`) to `71.19%` (`macro_F1 = 0.7474`).
- **Limitations:** Wrist PRV (`RMSSD`) remains substantially corrupted during movement and lacks cardiovascular pathology endpoints.
