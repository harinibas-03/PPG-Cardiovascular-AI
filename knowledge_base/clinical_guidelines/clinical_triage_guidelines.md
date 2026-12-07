# Clinical Guidelines: Hypertension, Atherosclerotic Triage & Screening

## Screening vs. Diagnostic Confirmation
Clinical screening algorithms are designed to stratify asymptomatic or high-risk individuals in primary care and ambulatory settings, identifying candidates who warrant formal clinical evaluation:
1. **Screening Goal**: High sensitivity (recall) to minimize false negatives (avoiding missed disease cases), balanced by adequate specificity to prevent clinical overwhelm.
2. **Diagnostic Confirmation**: Requires gold-standard clinical instrumentation:
   - For Hypertension: Calibrated 24-hour Ambulatory Blood Pressure Monitoring (ABPM) or standardized office auscultation following AHA/ESC protocols.
   - For CAD: Exercise treadmill stress test (TMT), myocardial perfusion scintigraphy (SPECT), stress echocardiography, or invasive coronary angiography.

## Multimodal Laboratory Biomarkers
When combining optical PPG wearable signals with electronic health record (EHR) data, the following reference biomarkers provide complementary vascular context:
- **Total Cholesterol (TC)**: Desirable < 200 mg/dL.
- **Low-Density Lipoprotein Cholesterol (LDL-C)**: Primary atherogenic driver. Target < 100 mg/dL for moderate risk, < 70 mg/dL for high risk, < 55 mg/dL for very high risk.
- **High-Density Lipoprotein Cholesterol (HDL-C)**: Protective factor. Normal > 40 mg/dL (men), > 50 mg/dL (women).
- **Triglycerides (TG)**: Normal < 150 mg/dL. Elevated levels contribute to vascular residual risk.
- **High-Sensitivity C-Reactive Protein (hs-CRP)**: Systemic vascular inflammation marker. Low risk < 1.0 mg/L; High risk > 3.0 mg/L.
- **High-Sensitivity Cardiac Troponin (hs-cTnI / hs-cTnT)**: Biomarker of acute myocardial injury and cardiomyocyte necrosis. Elevated in acute coronary syndromes and severe subclinical ischemia.
- **Glycated Hemoglobin (HbA1c)**: Diabetic vascular risk indicator. Target < 5.7% (normal), 5.7-6.4% (prediabetes), >= 6.5% (diabetes mellitus).

## Ethical Responsibilities in Medical Machine Learning
- An algorithmic screening alert must be explicitly presented as an automated risk stratifier, **never** as a definitive medical diagnosis.
- All high-risk alerts must instruct the patient or provider to seek comprehensive clinical assessment.
- External imaging inputs (e.g., CT Coronary Calcium Scoring) must always be identified by their true provenance and never misattributed to optical sensor estimates.

