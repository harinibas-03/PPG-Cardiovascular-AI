# Photoplethysmogram (PPG) Optical Sensing Principles

## Optical Signal Acquisition
Photoplethysmography (PPG) is an uncomplicated, non-invasive optical technique that measures blood volume changes in the microvascular bed of tissue. Light emitted from an LED (typically green, red, or infrared) is transmitted through or reflected from the skin and microvasculature. The photodetector measures the amount of light absorbed or reflected.

## Green Light vs. Infrared in Wearables and Smartphones
1. **Green Wavelengths (~525-535 nm)**:
   - Green light demonstrates an absorption peak for oxyhemoglobin and deoxyhemoglobin that is orders of magnitude higher than infrared light.
   - It possesses a shallower penetration depth (~1-2 mm into the dermis), making it significantly less susceptible to deeper venous pooling artifacts and motion drift during ambulatory daily activities.
   - For smartphone contact camera sensors (such as Eka Care Spandan-1M), the green channel of the CMOS sensor is typically utilized due to its optimal signal-to-noise ratio in human skin phototypes (Fitzpatrick scales I through VI).

2. **Infrared Wavelengths (~880-940 nm)**:
   - Greater penetration depth into subcutaneous tissue.
   - Commonly paired with red light (~660 nm) in pulse oximeters to determine arterial oxygen saturation (SpO2) via the ratio-of-ratios of pulsatile (AC) to non-pulsatile (DC) components.

## Waveform Morphology & The Cardiac Cycle
A single pulse wave comprises two primary phases:
1. **Anacrotic Phase (Systolic Upstroke)**:
   - Rapid rise in optical absorption corresponding to ventricular systole and rapid ejection of blood into the aorta.
   - The systolic peak (P1) indicates maximal arterial distension under pulse pressure.
2. **Catacrotic Phase (Diastolic Runoff)**:
   - Gradual decay as blood propagates peripherally.
   - Marked by the **dicrotic notch**, which marks the closure of the aortic valve and the transient backward pressure wave.
   - Followed by the **diastolic reflection peak (P2)**, produced by reflections from peripheral impedance mismatches (e.g., renal and iliac branch points).

## Physiological Variations
- **Pulse Width at 50% Amplitude (PW50)**: Broadens with systemic vascular resistance and elevated sympathetic tone.
- **Crest Time (Systolic Rise Time)**: Reflects myocardial contractility (dP/dt) and proximal aortic compliance. Lengthened crest time can indicate arterial stiffening or proximal stenosis.
- **Reflection Index (RI) & Augmentation Index (AI)**: $AI = \frac{P_2}{P_1}$. Increases with arterial stiffness and advancing vascular age.

