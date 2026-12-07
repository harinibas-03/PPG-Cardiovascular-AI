# PPG Signal Preprocessing, Filtering, and Signal Quality Auditing

## Noise Sources in Optical Waveforms
Optical recordings from mobile camera sensors and wearables are prone to several distinct noise mechanisms:
1. **Baseline Drift (Wander)**: Caused by respiration (0.1-0.3 Hz), vasomotor Mayer waves, and ambient temperature changes.
2. **Motion Artifacts (MA)**: Sub-millimeter displacements between sensor and dermal surface, causing significant transient baseline excursions that distort pulse amplitude.
3. **Powerline Interference**: 50 Hz or 60 Hz electromagnetic coupling.
4. **High-Frequency Thermal Noise**: High-frequency electronic detector noise.

## Standard Preprocessing Pipeline
1. **Bandpass Filtering**:
   - Zero-phase 4th-order Butterworth bandpass filter.
   - Low cut-off: 0.5 Hz (30 BPM) eliminates low-frequency baseline drift and respiratory wander without phase distortion.
   - High cut-off: 8.0 Hz (480 BPM) attenuates high-frequency noise and mains interference while preserving crucial APG inflection waves (up to 7-8 Hz).
2. **Normalization**:
   - Z-Score standardization ($\mu=0, \sigma=1$) ensures numerical stability across recordings with varying optical gain and illumination conditions.
   - Robust median-IQR scaling is employed when outlier transient spikes are detected.
3. **Systolic Peak Detection**:
   - Dynamic thresholding combining local adaptive moving averages with relative refractory periods (minimum inter-peak distance corresponding to physiological heart rate limits, e.g., 30-220 BPM).

## Signal Quality Indices (SQI)
Before feeding a signal into machine learning feature extractors, quality gating is mandatory:
- **Skewness SQI (sSQI)**: Measures asymmetry of the optical pulse distribution. Normal pulsatile waves exhibit positive skewness. $sSQI > 0.0$ is typical for physiological pulse waves.
- **Kurtosis SQI (kSQI)**: Measures peakedness. Physiological PPG signals show moderate kurtosis ($kSQI \approx 2.5 - 5.0$).
- **Power Spectrum Ratio SQI (pSQI)**: Computes the ratio of spectral power in the physiological cardiac band (0.8 - 4.0 Hz, 48 - 240 BPM) relative to total spectral power (0.5 - 8.0 Hz). Acceptable signals must satisfy $pSQI \ge 0.40$.
- **Perfusion Index (PI)**: Ratio of pulsatile AC amplitude to baseline DC absorption: $PI = \frac{\text{AC}}{\text{DC}} \times 100\%$. Reflects local vascular perfusion.

