# Stage 3 Report: Cohort-Specific Risk & Physiological Analysis Modules

**Date:** December 13, 2026  
**Package:** `arohan_ppg_cvd/cohort_analysis/` ([__init__.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/__init__.py))  
**Experiment Script & Artifact:** [run_stage3_cohort_experiments.py](file:///c:/Internship-1/scripts/run_stage3_cohort_experiments.py) | [stage3_cohort_results.json](file:///c:/Internship-1/reports/stage3_cohort_results.json)  
**Test Suite:** [test_cohort_analysis.py](file:///c:/Internship-1/tests/test_cohort_analysis.py)

---

## 1. Architecture & Isolation Guarantees

Stage 3 adds four strictly independent research analyzers around Arohan's baseline pipeline without modifying `models/clinical_cvd_model.joblib`, `models/unsupervised_kmeans.joblib`, `models/synthetic_*.joblib`, `ArohanPredictor`, or `dashboard/app.py`:

| Module | File | Dataset Scope & Target | CV Strategy |
| :--- | :--- | :--- | :--- |
| **`AuricleHeartFailureAnalyzer`** | [auricle_hf.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/auricle_hf.py) | Auricle (`N=70`, `42 HC` vs `28 HFC`, `856` 30s windows) | 5-fold `StratifiedGroupKFold` (`participant_id`) + age/sex residualization + age `21–57` matched subset |
| **`PTTVascularAnalyzer`** | [ptt_vascular.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/ptt_vascular.py) | PulseTransitTime (`N=22`, `66` records, `1,043` 30s windows) | 5-fold `GroupKFold` (`participant_id`) for `sit_only` & `all_activities` |
| **`LifeSnapsLifestyleAnalyzer`** | [lifesnaps_lifestyle.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/lifesnaps_lifestyle.py) | LifeSnaps (`N=71`, `66` adherent, `7,410` daily rows) | 5-fold `GroupKFold` / `StratifiedGroupKFold` + intra-subject baselines & clustering |
| **`PPGDaliaActivityAnalyzer`** | [dalia_activity.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/dalia_activity.py) | PPG-DaLiA (`N=15`, `4,310` 30s windows across 9 states) | 15-fold Leave-One-Subject-Out (`LeaveOneGroupOut` / `StratifiedGroupKFold`) |
| **Shared Validation Helpers** | [common.py](file:///c:/Internship-1/arohan_ppg_cvd/cohort_analysis/common.py) | In-fold imputation, scaling, linear residualization, ECG R-peaks, PAT/PTT, Bland-Altman | Disjoint `participant_id` assertions on every fold |

---

## 2. Per-Dataset Experimental Results

### Dataset 1: Auricle — Heart Failure (`HFC`) vs. Healthy (`HC`) Analysis

* **Cohort Balance & Confounding:** `70` participants (`42 HC`, `28 HFC`, `856` 30s windows across `107` sessions). `HC` mean age = **`27.4 yrs`** vs `HFC` mean age = **`51.2 yrs`**.
* **Age-Matched Overlap (`21–57 yrs`):** `54` participants (`37 HC` mean `28.5 yrs`, `17 HFC` mean `42.2 yrs`, `688` windows).
* **Subject-Level Out-of-Fold Classification Results:**

| Experiment | Subjects (`HC`/`HFC`) | Accuracy | Balanced Acc | Sensitivity | Specificity | F1-Score | AUROC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_majority` | 70 (`42/28`) | 0.6000 | 0.5000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 | 0.4000 |
| `confounder_demographics_only` (Age, Sex, H, W) | 70 (`42/28`) | 0.8000 | 0.7976 | 0.7857 | 0.8095 | 0.7586 | 0.8563 | 0.7909 |
| `ppg_only_noninvasive` (Finger + Ear PPG) | 70 (`42/28`) | 0.9286 | 0.9286 | **0.9286** | 0.9286 | 0.9123 | 0.9906 | 0.9868 |
| `multimodal_physiology_rf` (PPG+ECG+PAT+SCG+Resp) | 70 (`42/28`) | 0.9286 | 0.9167 | 0.8571 | 0.9762 | 0.9057 | 0.9847 | 0.9806 |
| `multimodal_physiology_age_sex_residualized` | 70 (`42/28`) | **0.9714** | **0.9643** | **0.9286** | **1.0000** | **0.9630** | **0.9915** | **0.9906** |
| `age_matched_demographics_only` (`21–57 yrs`) | 54 (`37/17`) | 0.7593 | 0.7448 | 0.7059 | 0.7838 | 0.6486 | 0.8092 | 0.6818 |
| `age_matched_multimodal_rf` (`21–57 yrs`) | 54 (`37/17`) | **0.9259** | **0.8824** | 0.7647 | **1.0000** | **0.8667** | **0.9746** | **0.9563** |

* **Physiological Differences (Cohort Medians, `HC` vs `HFC`):**
  * Finger PPG crest ratio (`0.226` vs `0.353`), `PW50` (`0.385` vs `0.264`), APG aging index (`-1.206` vs `-3.453`), `pat_finger_foot_ms` (`277.0` vs `308.5 ms`), `pat_finger_foot_std_ms` (`8.47` vs `57.06 ms`), and `ear_to_finger_pat_diff_ms` (`2.5` vs `37.0 ms`).
  * Per-subject error audit (`multimodal_physiology_rf`): `5/70` misclassified (`HC_42` age 37 FP prob `0.563`; and 4 young HFC males ages `21–34`: `HFC_106`, `HFC_117`, `HFC_121`, `HFC_124`, 3 of whom were NYHA Class 1).
* **What Auricle Can & Cannot Establish:** Demonstrates strong physiological separation beyond demographics alone (`0.9746` AUROC even inside ages `21–57` vs `0.8092` demographics-only), but **cannot** separate HF pathology from beta-blocker/diuretic medication effects or Atrial Fibrillation (`12/28` HFC had AFib), and `N=70` is far too small for diagnostic claims.

---

### Dataset 2: Pulse Transit Time — Vascular & Experimental BP Analysis

* **Cohort & Quality:** `22` healthy subjects, `66` recordings, `1,043` 30s windows (`336` `sit`, `353` `walk`, `354` `run`).
* **Physiological Correlations (`sit_only`, `n=336` windows):**
  * `pat_ir_foot_ms` vs DBP: **`r = -0.562`**, vs SBP: **`r = -0.449`**
  * `pat_grn_foot_ms` vs DBP: **`r = -0.456`**, vs SBP: **`r = -0.430`**
  * `ptt_ir_prox_dist_ms` vs DBP: **`r = -0.360`**, vs SBP: **`r = -0.246`**
  * Load-cell contact force (`lc1_mean`) correlated inversely with `pat_grn_foot_ms` (`r = -0.401`), showing cuffless PAT sensitivity to finger clip compression.
* **Cross-Subject Uncalibrated BP Estimation (`GroupKFold`, `21–22` subjects) — Experimental Research Estimates Only:**

| Subset & Target | Model | Subject MAE (`mmHg`) | Subject RMSE | Subject $R^2$ | Subject Pearson $r$ | Bland-Altman Bias ± 1.96 SD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sit_only` **SBP** | `mean_baseline` | **8.518** | **11.618** | -0.1337 | -0.4976 | +0.05 ± 23.33 |
| `sit_only` **SBP** | `demographics_ridge` | 11.083 | 16.166 | -1.1952 | -0.3223 | -2.30 ± 32.14 |
| `sit_only` **SBP** | `vascular_rf` | 8.967 | 11.803 | -0.1702 | -0.0472 | -0.89 ± 23.64 |
| `sit_only` **DBP** | `mean_baseline` | 6.267 | 7.829 | -0.0937 | -0.4054 | +0.05 ± 15.72 |
| `sit_only` **DBP** | `vascular_rf` | **5.290** | **7.173** | **+0.0820** | **+0.3575** | -0.49 ± 14.37 |
| `all_activities` **DBP** | `vascular_rf` | 5.968 | 7.653 | +0.0708 | +0.2793 | -0.03 ± 15.35 |

* Within-record pre-to-post `delta_sbp` vs `delta_pat_grn` correlation was weak (`n=57` records, `r = 0.1406`, `p = 0.297`).
* **What PTT Can & Cannot Establish:** Confirms the expected negative physiological PAT–BP correlation at rest (`r = -0.43` to `-0.56`), and **proves that uncalibrated cross-subject cuffless BP prediction from short-finger PAT/PPG does not beat the population mean for SBP (`MAE ~9 mmHg`) and fails AAMI clinical error bounds** (`LoA ±14` to `±24 mmHg`).

---

### Dataset 3: LifeSnaps — Longitudinal Sleep, HR, HRV, SpO2 & Stress Analysis

* **Missingness & Adherence Quality Gate:** `7,410` daily rows across `71` participants (`30` zero-placeholders masked in `rmssd`, `31` in `nremhr`, `78` in breathing rate). Missingness: `scl_avg` `94.87%`, `spo2` `82.86%`, `stress_score` `74.68%`, `rmssd` `67.00%`, `sleep_efficiency` `52.08%`, `resting_hr` `40.32%`. **`66/71`** participants passed `>= 14` valid HR days (median adherence `71.8%`).
* **Subject-Grouped Next-Day Modeling (`GroupKFold` across `66` subjects, `4,071` consecutive day-pairs):**
  * **Next-Day Resting HR:** `ridge_longitudinal` (`window MAE = 1.007 BPM`, `R² = 0.9691`, `subject MAE = 0.155 BPM`) vs `persistence_baseline` (`MAE = 1.009 BPM`, `R² = 0.9688`) vs `mean_baseline` (`MAE = 5.861 BPM`). Most predictive power reflects high day-to-day RHR persistence rather than exogenous sleep/step predictors.
  * **Next-Day High Stress (`stress_score >= 75`, `36` subjects / `1,857` pairs):** `rf_stress_predictors` achieved window `AUROC = 0.6897` (`F1 = 0.6639`) and subject `AUROC = 0.6214` (`Balanced Acc = 0.6111`) vs majority baseline (`AUROC = 0.5000`).
* **Lifestyle Phenotypes (K-Means `k=3`, `N=66`, silhouette `0.2728`):**
  * Cluster 0: Balanced active (`mean_resting_hr = 61.35`, `rmssd = 52.29 ms`, `sleep_eff = 94.4%`, `9,826` steps/day)
  * Cluster 1: Elevated RHR / lower HRV & steps (`mean_resting_hr = 70.66`, `rmssd = 28.23 ms`, `7,193` steps/day)
  * Cluster 2: High-step (`11,439` steps/day) with markedly lower recorded `sleep_eff = 53.6%`
* **What LifeSnaps Can & Cannot Establish:** Captures free-living adherence patterns, autonomic drift, and multi-day wellness phenotypes, but **cannot** diagnose cardiovascular disease (no clinical endpoints, high sensor missingness, coarse binned demographics).

---

### Dataset 4: PPG-DaLiA — Activity & Motion-Reliability Analysis

* **Cohort:** `15` subjects (`S1`–`S15`), `4,310` 30-second windows (`50.6%` within `5 BPM` of `700 Hz` chest ECG R-peaks).
* **Movement Intensity vs. Signal Quality & Accuracy Curve:**
  * `<0.03g_rest` (`n=775`): `86.5%` within `5 BPM` | HR MAE = **`2.48 BPM`** | RMSSD MAE = `147.78 ms`
  * `0.03–0.08g_sedentary` (`n=997`): `61.6%` | HR MAE = `5.14 BPM`
  * `0.08–0.15g_light` (`n=708`): `48.4%` | HR MAE = `7.56 BPM`
  * `0.15–0.25g_moderate` (`n=877`): `34.0%` | HR MAE = `12.56 BPM`
  * `>=0.25g_vigorous` (`n=953`): `26.7%` | HR MAE = **`14.62 BPM`** | RMSSD MAE = `273.67 ms`
* **15-Fold Leave-One-Subject-Out (LOSO) Evaluations:**
  * **HR Reliability Classification (`|HR_err| <= 5 BPM`):** `motion_aware_sqi_rf` achieved window `AUROC = 0.7617` (`F1 = 0.6803`, `Balanced Acc = 0.6993`) vs `optical_sqi_only_rf` (`AUROC = 0.7150`, `F1 = 0.6156`) and `baseline_majority` (`AUROC = 0.4028`).
  * **HR Error Regression (`|HR_err|`):** `motion_aware_sqi_rf` reduced window MAE to **`6.473 BPM`** (`r = +0.3606`) vs `optical_sqi_only_rf` (`6.840 BPM`) and `mean_baseline` (`7.520 BPM`).
  * **8-Class Daily Activity Recognition (`3,145` labeled non-transient windows, 15-fold LOSO):** Adding wrist `BVP + EDA + TEMP` to `ACC` increased accuracy from **`62.73%`** (`ACC-only`, `macro_F1 = 0.6499`) to **`71.19%`** (`macro_F1 = 0.7474`, `balanced_accuracy = 0.7625`).
* **Per-Subject Heterogeneity (`15` subjects):** Gated HR MAE ranged from `1.93 BPM` (`S7`, `75.6%` reliable) and `2.28 BPM` (`S13`, `69.7%` reliable) up to `10.93 BPM` (`S5`, high exercise tachycardia ~125.8 BPM).
* **What PPG-DaLiA Can & Cannot Establish:** Establishes reproducible wrist-PPG HR reliability bounds across real-world motion and improves activity classification with multimodal physiology, but shows wrist PRV (`rmssd`) remains substantially noisy under motion and lacks cardiovascular pathology labels.

---

## 3. Preservation & Unresolved Issues

1. **Original Models & Dashboard Unchanged:** `models/clinical_cvd_model.joblib`, `models/unsupervised_kmeans.joblib`, `models/synthetic_*.joblib`, `ArohanPredictor`, and [dashboard/app.py](file:///c:/Internship-1/dashboard/app.py) were **not** modified or retrained.
2. **Unresolved Research Limitations:**
   - `Auricle` still has inherent class-age asymmetry (`27.4` vs `51.2 yrs`) and `12/28` AFib co-occurrence in `HFC` that cannot be eliminated without larger balanced cohorts.
   - `PulseTransitTime` uncalibrated cross-subject SBP estimation remains weak (`R² < 0`), requiring subject-specific cuff calibration for practical BP tracking.
   - `data/wearable_datasets/` (`53.03 GiB`) and `reports/stage3_cohort_results.json` should be reviewed before any git staging (`data/wearable_datasets/` must remain excluded from GitHub).
