# Arohan AI Model Suite: Architecture, Datasets, and Validation Boundaries

## System Architecture Overview
The Arohan PPG Cardiovascular AI platform operates a multi-branch hybrid learning system:
1. **Branch A (Structured Physiology, 74-D / 75-D)**: Handcrafted time-domain, frequency-domain, morphological, and higher-order APG/VPG derivative features extracted via `PPGFeatureExtractor`.
2. **Branch B (Unstructured Waveform 1D CNN Encoder, 32-D)**: Continuous PPG waveforms standardized to 512 points, processed through multi-scale 1D convolutional filter banks ($k=7, 15, 31$), dual temporal pooling (Global Average + Global Max), and random orthogonal projection to generate a 32-D latent embedding (`DeepWaveformEncoder`).
3. **Branch C (Unsupervised Representation, 5-D)**: K-Means clustering ($k=5$) trained on real Indian optical PPG recordings (`unsupervised_kmeans.joblib`), outputting soft centroid distance affinities.
4. **Branch D (Multimodal EHR / Lab Vector, 10-D)**: Tabular clinical laboratory biomarkers defined in `MultimodalPatientRecord`.

## Model Inventory & Provenance

### 1. `clinical_cvd_model.joblib` (Supervised Multimodal CVD Classifier)
- **Target Task**: Binary classification of Healthy Normotensive Controls ($N=59$ subjects / 177 segments) vs. Cardiovascular Disease / Vascular Pathology ($N=84$ subjects / 252 segments; Stage 1 & 2 Hypertension, cerebral infarction, cerebrovascular disease).
- **Training Source**: Peer-reviewed PPG-BP Database (Liang et al., Nature Scientific Data, 2018, Guilin People's Hospital).
- **Validation**: Zero-leakage subject-level split (36 held-out test subjects / 108 segments).
- **Diagnostic Boundary**: Classifies Healthy vs. CVD/Hypertension. It is **NOT** a CAD-specific model and was trained on an external clinical cohort. It has not been clinically validated for Indian populations.

### 2. `unsupervised_kmeans.joblib` (Indian Spandan Pulse Morphology)
- **Target Task**: Unsupervised clustering of pulse wave shapes into 5 geometric morphological archetypes ($k=5$).
- **Training Source**: 500 real Indian smartphone optical PPG recordings from the Spandan-1M-V1.0 dataset (Eka Care).
- **Diagnostic Boundary**: Represents purely geometric groupings (e.g., sharp systolic rise, prominent dicrotic notch, broad pulse width, attenuated reflection). It carries **NO** clinical CAD/CVD diagnostic label.

### 3. `synthetic_hybrid_model.joblib` (Synthetic Workflow Demonstration)
- **Target Task**: Binary classification between simulated Waveform Pattern A and Waveform Pattern B (1,000 simulated recordings).
- **Diagnostic Boundary**: Purely algorithmic demonstration of the hybrid K-Means + Random Forest workflow. Pattern A and Pattern B **DO NOT** represent medically confirmed diseases.

