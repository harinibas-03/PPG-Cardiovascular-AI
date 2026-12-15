# Stage 4 Report: Schema Extension, Gated Late Fusion & RAG Provenance

**Date:** December 13, 2026  
**Core Engine & Schema:** [multimodal_schema.py](file:///c:/Internship-1/arohan_ppg_cvd/models/multimodal_schema.py) | [gated_fusion.py](file:///c:/Internship-1/arohan_ppg_cvd/models/gated_fusion.py)  
**Ablation Script & Results:** [run_stage4_ablations.py](file:///c:/Internship-1/scripts/run_stage4_ablations.py) | [stage4_ablation_results.json](file:///c:/Internship-1/reports/stage4_ablation_results.json)  
**Integration Test Suite:** [test_stage4_multimodal_integration.py](file:///c:/Internship-1/tests/test_stage4_multimodal_integration.py) (`94 passed in 37.82s` across full suite)

---

## 1. Final Parallel Architecture & Flow Diagram

Stage 4 integrates the wearable research modules around Arohan's existing clinical PPG pipeline **without modifying, retraining, or overwriting** `models/clinical_cvd_model.joblib` or `ArohanPredictor`. The original single-channel PPG baseline runs in parallel and remains explicitly separated from the optional Stage 4 multimodal research assessment:

```mermaid
flowchart TD
    WD["Wearable & Patient Data<br/>(PPG, optional ECG / IMU / Sleep / Vitals)"] --> MSP["Modality-Specific Processing<br/>(Stage 1 Adapters + Extractor + 1D CNN)"]
    MSP --> BASE_PPG["Preserved Original Clinical PPG Model<br/>(models/clinical_cvd_model.joblib via ArohanPredictor)<br/>75 Features + 32-D Embedding Only"]
    MSP --> QA["Quality Assessment & Origin Gating<br/>(Optical SQI, Motion-Aware SQI, Adherence Gate,<br/>Measured vs Experimental Origin Check)"]
    QA --> GLF["Gated Multimodal Late Fusion<br/>(GatedMultimodalFusionEngine:<br/>Prior Weights × Quality Gate + Renormalization)"]
    S3["Isolated Stage 3 Research Insights<br/>(Stage3ResearchBridge: Auricle / PTT / LifeSnaps / PPG-DaLiA)"] --> GLF
    GLF --> MRA["Separate Multimodal Research Assessment<br/>(Probability, Score, Contributing Weights, Warnings)"]
    BASE_PPG --> DASH["Streamlit Dashboard<br/>(Side-by-Side Comparison + Provenance Table)"]
    MRA --> DASH
    BASE_PPG --> RAG["RAG Explanation Engine<br/>(ModelContextAdapter + ClinicalExtractiveGenerator + KB)"]
    MRA --> RAG
    RAG --> DASH
```

---

## 2. Extended Patient Data Schema (`multimodal_schema.py`)

Extended while maintaining full backward compatibility with legacy `ClinicalLabBiomarkers`, `MultimodalPatientRecord.to_dict()`, `MultimodalPatientRecord.get_fused_feature_vector()`, and `MultimodalFusionCoordinator`:

* **`ModalityProvenance`**: Tracks `modality_name`, `available`, `value_origin` (`measured`, `measured_cuff`, `measured_cnap`, `experimental_estimate`, `synthetic`, `external_supplied`, `unavailable`, `invalid`), `source_dataset`, `timestamp_iso`, `sampling_rate_hz`, `unit`, `quality_acceptable`, `quality_score`, and `notes`.
* **Structured Modality Containers**:
  * **`PPGModalityData`**: Heart rate, PRV (`RMSSD`, `SDNN`), morphology (`APG Aging Index`, `PW50`, `Crest Time Ratio`, `AIx`, `RI`), perfusion, SQI (`sSQI`, `kSQI`, `pSQI`), and unmodified `baseline_cvd_risk_prob`.
  * **`ECGModalityData`**: Heart rate, R-peak count, ECG HRV (`RMSSD`, `SDNN`), and `pat_foot_ms` / `pat_peak_ms` / `ptt_local_ms`.
  * **`IMUModalityData`**: `acc_dyn_rms_g`, `gyro_rms_dps`, `motion_regime`, `motion_sqi_score`, `ppg_acc_spectral_coherence`, and HR reliability estimate.
  * **`SleepModalityData`**: `sleep_duration_hours`, `sleep_efficiency_pct`, deep/REM ratios, nocturnal RMSSD, NREM HR, `adherence_days`, `passes_adherence_gate`, and phenotype cluster.
  * **`VitalsModalityData`**: Systolic/diastolic BP, explicit `bp_origin`, SpO2, respiratory rate, temperature, and load-cell contact pressure.
  * **`ResearchInsightsModality`**: Cohort-isolated slots for Auricle, Pulse Transit Time, LifeSnaps, and PPG-DaLiA outputs (`Stage3ResearchBridge` never pools participants across datasets).
* **`build_stage4_patient_record(...)`**: Constructs provenance-complete records from real uploads or multi-sensor streams while recording unprovided modalities cleanly as `unavailable` (never inserting synthetic defaults).

---

## 3. Gated Late Fusion & Missing / Quality Handling (`gated_fusion.py`)

`GatedMultimodalFusionEngine` (`stage4_gated_late_fusion_v1`) computes an independent research assessment:

1. **Prior Weights**: `PPG (0.40)`, `ECG (0.25)`, `Sleep (0.15)`, `IMU (0.10)`, `Vitals (0.10)`.
2. **Quality & Origin Gates**:
   * **Unavailable Modalities (`available=False`)**: Effective weight forced to `0.0`, excluded from the denominator, and logged with a non-fabrication notice.
   * **Optical PPG SQI Gate (`GATED_OUT_LOW_QUALITY`)**: Segments failing `is_acceptable` (`pSQI`/`kSQI`) receive `0.0` weight. Simultaneous high dynamic IMU motion (`acc_dyn_rms_g`) attenuates optical PPG weight multiplicatively via `motion_sqi_score`.
   * **Experimental BP Gate (`GATED_OUT_EXPERIMENTAL_ONLY`)**: Uncalibrated PTT/PAT blood pressure (`bp_origin="experimental_estimate"`) receives `0.0` weight in clinical vitals scoring so unvalidated cuffless regressions never imitate cuff BP.
   * **Sleep Adherence Gate**: Sleep metrics failing wear adherence (`passes_adherence_gate=False`) receive `0.0` weight.
   * **All-Failed Refusal**: If zero modalities pass quality gates (`weight_sum <= 1e-12`), fusion refuses to fabricate an assessment (`status="insufficient_valid_modalities"`, `research_probability=None`).
3. **Dynamic Renormalization**: Weights over passing modalities are normalized to sum to `1.0`, returning full per-modality `effective_weight`, `status`, `quality_score`, `source_dataset`, `timestamp_iso`, `value_origin`, and missing/caveat warnings alongside the unchanged `original_ppg_baseline`.

---

## 4. RAG & Dashboard Integration

### RAG Provenance Integration (`arohan_ppg_cvd/rag/`, `knowledge_base/`)
* Added [multimodal_stage3_stage4_research.md](file:///c:/Internship-1/knowledge_base/model_documentation/multimodal_stage3_stage4_research.md) documenting gated late fusion, origin tags, and Stage 3 cohort findings/limits.
* Extended `ModelContextAdapter.build_context_summary` and `format_as_prompt_block` in [model_context.py](file:///c:/Internship-1/arohan_ppg_cvd/rag/model_context.py) with optional `multimodal_record` and `gated_fusion_result` arguments while preserving backward compatibility.
* Extended `ClinicalExtractiveGenerator._correlate_with_model_telemetry` in [llm_generator.py](file:///c:/Internship-1/arohan_ppg_cvd/rag/llm_generator.py) to report baseline vs. separate multimodal scores, exact modality weights/sources/timestamps, unavailable/gated channels, and cohort-specific caveats (Auricle age confounding, PTT uncalibrated `SBP R² < 0`, LifeSnaps wellness-only scope, PPG-DaLiA motion degradation) while keeping insufficient-evidence fallback intact.

### Dashboard Integration ([app.py](file:///c:/Internship-1/dashboard/app.py))
* Added the **Stage 4 Quality-Gated Multimodal Research Assessment** section inside `Fusion Layers`, retaining all existing cards and JSON preview cleanly.
* Displays side-by-side comparison cards for **Original Clinical PPG Baseline (Preserved)** vs. **Separate Multimodal Research Assessment (Non-Diagnostic)**, interactive input configuration modes (defaulting to single-channel PPG only), isolated Stage 3 cohort attachment controls, a live **Modality Availability, Quality Gate, Weight, Origin, Source & Timestamp Table**, missing-modality / experimental warnings, and connected context inside `RAG Assistant`.

---

## 5. Experimental Evaluation & Ablation Results ([stage4_ablation_results.json](file:///c:/Internship-1/reports/stage4_ablation_results.json))

### 5.1 Original Baseline Invariance & Gating Behavior (`ArohanPredictor` Probe)
| Configuration | Original `ArohanPredictor` P(CVD) | Stage 4 Research Score | Contributing Modalities & Effective Weights |
| :--- | :---: | :---: | :--- |
| `ppg_only_backward_compatible` | **0.5479** | 55 | `ppg: 100.0%` (`ecg/imu/sleep/vitals = 0%`) |
| `ppg_plus_ecg_rest_imu_sleep_cuff_bp` | **0.5479** | 32 | `ppg: 38.85%`, `ecg: 25.36%`, `sleep: 14.37%`, `imu: 11.27%`, `vitals: 10.14%` |
| `ppg_plus_experimental_ptt_bp_and_vigorous_imu` | **0.5479** | 45 | `ppg: 52.12%`, `ecg: 34.02%`, `imu: 13.86%`, `sleep: 0.0%`, `vitals: 0.0%` (experimental BP gated out) |

### 5.2 PhysioNet Auricle Subject-Grouped Modality & Gating Ablations (`N=70`, 5-Fold `StratifiedGroupKFold`)
| Experiment Condition | Subjects | Accuracy | Balanced Acc | Sensitivity | Specificity | F1-Score | AUROC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `demographics_confounder` (Age, Sex, H, W) | 70 | 0.8000 | 0.7976 | 0.7857 | 0.8095 | 0.7586 | 0.8563 | 0.7909 |
| `ppg_only` (Finger + Ear PPG baseline) | 70 | 0.9286 | 0.9286 | 0.9286 | 0.9286 | 0.9123 | 0.9906 | 0.9868 |
| `ecg_pat_only` (ECG + PAT features) | 70 | 0.8000 | 0.7738 | 0.6429 | 0.9048 | 0.7200 | 0.8588 | 0.8604 |
| `scg_resp_only` (SCG + Respiration) | 70 | 0.6857 | 0.6488 | 0.4643 | 0.8333 | 0.5417 | 0.6973 | 0.6619 |
| **`all_modalities_gated_fusion`** | 70 | **0.9429** | **0.9286** | 0.8571 | **1.0000** | **0.9231** | **0.9813** | 0.9786 |
| **`missing_scg_resp_renormalized`** | 70 | **0.9571** | **0.9464** | 0.8929 | **1.0000** | **0.9434** | 0.9762 | 0.9745 |
| `missing_ecg_pat_renormalized` | 70 | 0.9143 | 0.9107 | 0.8929 | 0.9286 | 0.8929 | 0.9898 | 0.9859 |
| `corrupted_ppg_ungated` (50% adversarial PPG noise) | 70 | 0.5143 | 0.4881 | 0.3571 | 0.6190 | 0.3704 | 0.6845 | 0.5764 |
| **`corrupted_ppg_sqi_gated`** (SQI gates corrupted PPG to 0) | 70 | **0.8286** | **0.8036** | **0.6786** | **0.9286** | **0.7600** | **0.9133** | **0.8991** |
| `age_matched_21_57_gated_fusion` | 54 | 0.9074 | 0.8529 | 0.7059 | 1.0000 | 0.8276 | 0.9650 | 0.9496 |

### 5.3 PPG-DaLiA Motion-Aware Gating Ablation (`15` Subjects, `4,310` Windows vs. `700 Hz` Chest ECG)
| Gating Strategy | Retained Windows | Retention (%) | HR MAE (BPM) | Agreement `<= 5 BPM` | Wrist PRV RMSSD MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ungated_all_windows` | 4,310 | 100.00% | 8.666 | 50.56% | 239.18 ms |
| `optical_sqi_only_gate` | 4,310 | 100.00% | 8.666 | 50.56% | 239.18 ms |
| **`stage4_motion_aware_gate`** (`motion_sqi >= 0.65`) | **1,536** | **35.64%** | **3.764** | **74.22%** | **188.14 ms** |
| `rejected_noisy_motion_subset` | 2,774 | 64.36% | 11.380 | 37.45% | 267.45 ms |

---

## 6. Verification, Preservation & Unresolved Limitations

* **Complete Test Suite (`pytest tests/ -v`):** **`94 passed in 37.82s`** (0 failed, 0 skipped), covering Stages 1–4, uploads, RAG, dashboard navigation (`AppTest`), and Stage 4 integration/gating tests.
* **Model Preservation (Verified via `Get-FileHash models\*.joblib -Algorithm SHA256`):**
  * `clinical_cvd_model.joblib`: `8FC148BD5C0B92E31254045666C7829EE7834FE7529FF41E63D7B080E7E56064` (identical)
  * `synthetic_baseline_rf.joblib`: `8B903765EA79A17E5F0D335287CBA9A6C91987C01BB1CACD48208817704C370B` (identical)
  * `synthetic_hybrid_model.joblib`: `15FAD93FA2493DA0E96DF48876DC9F0C900284C4990CCFA5E6655AAEC9943479` (identical)
  * `unsupervised_kmeans.joblib`: `9322AC407A33CEFC684468A4CC39961B19FF22291295D31B24AFC3CBC49465C5` (identical)
* **Git Safety:** `data/wearable_datasets/` remains excluded via `.gitignore`; `git status -s` shows zero large dataset files tracked and no commits or pushes executed.
* **Limitations & Unresolved Issues:**
  1. Stage 4 heuristic fusion subscores for secondary modalities (`ECG/Sleep/Vitals`) provide a calibrated research index for wearable provenance/gating validation rather than a clinically cleared multi-disease risk score (clinical claims require prospective longitudinal outcome trials).
  2. Auricle class-age confounding (`27.4` vs `51.2 yrs`) and AFib prevalence remain intrinsic to the dataset; Pulse Transit Time uncalibrated cross-subject SBP remains weak (`R² < 0`).
  3. On Windows in sandboxed environments blocking local loopback sockets, Streamlit `AppTest` requires loopback permission (`BypassSandbox: true`) because Python `ProactorEventLoop` binds a loopback socketpair during test runner startup.
