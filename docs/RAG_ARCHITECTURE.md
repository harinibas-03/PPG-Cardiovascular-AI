# Arohan RAG System: Architecture & Workflow Guide

## 1. Executive Summary
The Arohan Medical Retrieval-Augmented Generation (RAG) system provides an evidence-grounded clinical intelligence layer on top of the existing Arohan Photoplethysmogram (PPG) Cardiovascular AI platform. 

It grounds answers directly in verified, peer-reviewed optical cardiology literature, signal processing methodologies, and clinical triage guidelines, while correlating dynamically with real-time model outputs (CVD risk scores, pulse morphology metrics, and Spandan K-Means cluster assignments).

---

## 2. System Architecture & Component Mapping

```
                                      ┌────────────────────────────────────────────────────────┐
                                      │              Peer-Reviewed Knowledge Base              │
                                      │ • ppg/               • cardiovascular/                 │
                                      │ • signal_processing/ • clinical_guidelines/            │
                                      │ • model_documentation/                                 │
                                      └───────────────────────────┬────────────────────────────┘
                                                                  │
                                                                  ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │             DocumentLoader & TextChunker               │
                                      │ • Clean Markdown/TXT/PDF parsing                       │
                                      │ • Section-aware header preservation                    │
                                      │ • Configurable window (size=380, overlap=60)           │
                                      └───────────────────────────┬────────────────────────────┘
                                                                  │
                                                                  ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │                   Embedding Generator                  │
                                      │ • TFIDFEmbedder (Deterministic, Local, Zero-dep)       │
                                      │ • HuggingFaceEmbedder (Optional neural plugin)         │
                                      │ • L2-normalized dense representation                   │
                                      └───────────────────────────┬────────────────────────────┘
                                                                  │
                                                                  ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │              VectorStore (In-Memory / JSON)            │
                                      │ • Exact Cosine Similarity Indexing                     │
                                      │ • Metadata mapping (Title, Section, Category, Chunk ID)│
                                      └───────────────────────────┬────────────────────────────┘
                                                                  │
                                                                  ▼
┌──────────────────────────────────────┐                          │
│     Active Arohan Model Suite        │                          │
│ • clinical_cvd_model.joblib (RF+CNN) │                          │
│ • unsupervised_kmeans.joblib (k=5)   │                          │
│ • PPGFeatureExtractor (74-D metrics) │                          │
│ • Spandan Optical Raw Telemetry      │                          │
└──────────────────┬───────────────────┘                          │
                   │                                              │
                   ▼                                              ▼
┌──────────────────────────────────────┐       ┌──────────────────────────────────────────────┐
│         ModelContextAdapter          │       │              MedicalRetriever                │
│ • Sensor metrics (HR, RMSSD, AGI)    │──────▶│ • Top-K semantic similarity search           │
│ • Supervised P(CVD) & Risk Score     │       │ • Category-based metadata filtering          │
│ • Provenance labeling (Live vs Sim)  │       │ • Similarity score thresholding (> 0.04)     │
└──────────────────────────────────────┘       └──────────────────────┬───────────────────────┘
                                                                      │
                                                                      ▼
                                               ┌──────────────────────────────────────────────┐
                                               │         ClinicalExtractiveGenerator          │
                                               │ • Evidence synthesis from top passages       │
                                               │ • Model telemetry explanation & alignment    │
                                               │ • Structured source citations [1], [2], [3]  │
                                               │ • Diagnostic boundary & ethics guardrails    │
                                               └──────────────────────┬───────────────────────┘
                                                                      │
                                                                      ▼
                                               ┌──────────────────────────────────────────────┐
                                               │      Streamlit 'RAG Assistant' Interface     │
                                               │ • Telemetry cards & quick prompts            │
                                               │ • Synthesized response & verified citations  │
                                               │ • Strict medical disclaimer                  │
                                               └──────────────────────────────────────────────┘
```

---

## 3. Knowledge Base Catalog

| Category | File | Description & Key Topics |
| :--- | :--- | :--- |
| `ppg/` | `ppg_principles.md` | Optical sensing principles, green (530 nm) vs IR wavelengths, pulsatile AC/DC components, pulse width at 50% (PW50), and crest time. |
| `ppg/` | `prv_hrv_analysis.md` | Pulse Rate Variability vs ECG Heart Rate Variability, pulse transit time (PTT) discrepancies, SDNN, RMSSD, pNN50, and spectral bands. |
| `cardiovascular/` | `arterial_stiffness_and_aging.md` | 1st derivative (VPG) velocity and 2nd derivative (APG) acceleration waves $a, b, c, d, e$, and the APG Aging Index ($\text{AGI} = \frac{b-c-d-e}{a}$). |
| `cardiovascular/` | `cvd_risk_stratification.md` | Hypertension staging (AHA/ESC), arteriosclerosis vs focal atherosclerosis, and why peripheral PPG cannot diagnose focal coronary artery stenosis (CAD). |
| `signal_processing/` | `signal_conditioning_and_sqi.md` | 4th-order Butterworth bandpass (0.5-8.0 Hz), baseline drift removal, and signal quality indices ($sSQI$, $kSQI$, $pSQI$, perfusion index). |
| `clinical_guidelines/` | `clinical_triage_guidelines.md` | Screening vs diagnostic confirmation, reference blood panels (Lipids, hs-CRP, hs-cTnI, HbA1c), and ethical medical machine learning. |
| `model_documentation/` | `arohan_model_architecture.md` | Complete architecture breakdown of `clinical_cvd_model.joblib` (PPG-BP Database benchmark), `unsupervised_kmeans.joblib` (500 real Spandan recordings), and synthetic hybrid pipelines. |

---

## 4. Adaptation to Existing Arohan Models

The `ModelContextAdapter` ensures that the RAG assistant accurately references active session results:
1. **PPG Quality**: Inspects $sSQI$ and $pSQI$, explaining why a signal is clean or degraded.
2. **Physiological Features**: Interprets HR, RMSSD, SDNN, and APG Aging Index against normative demographic distributions.
3. **Supervised Predictions**: Cites the exact probability $P(\text{CVD})$ from `clinical_cvd_model.joblib`, explaining that it measures hypertensive vascular pathology rather than coronary stenosis.
4. **K-Means Pulse Clusters**: Cites the assigned Spandan morphological cluster ($k=5$), emphasizing that it is an unsupervised geometric pulse archetype without clinical disease status.
5. **Data Provenance**: Clearly segregates sensor-derived measurements from external laboratory entries (lipid assays) and simulated demo scenarios.

---

## 5. Medical Safety & Privacy Guardrails

- **Zero External API Calls**: The default pipeline runs 100% locally using scikit-learn and NumPy. No patient data or waveform embeddings are sent over the internet.
- **Diagnostic Boundary Protection**: The generator actively intercepts claims about Coronary Artery Disease (CAD), clarifying that catheterization, cardiac CT, or laboratory troponin assays are required for definitive CAD diagnosis.
- **Evidence Gating**: If a query has insufficient similarity with the knowledge base, the assistant explicitly states that evidence is insufficient rather than fabricating a response.

