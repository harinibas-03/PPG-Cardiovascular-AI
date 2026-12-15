"""Stage 4: Quality-Aware Gated Multimodal Late Fusion Engine.

Provides an independent, optional multimodal research assessment built on top of
Stage 1-3 adapters, motion-aware SQI, and cohort-isolated research modules.

CRITICAL ARCHITECTURAL GUARANTEES:
1. Never modifies, retrains, or overwrites `models/clinical_cvd_model.joblib`
   or `ArohanPredictor` outputs.
2. Always preserves the original single-channel PPG model prediction verbatim
   as `original_ppg_baseline`.
3. Never fabricates missing modalities or promotes experimental estimates (e.g.,
   uncalibrated PTT blood pressure) to clinically measured vitals.
4. Enforces quality-aware gating so low-quality, flatlined, or high-motion
   segments are downweighted or gated out transparently.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np

from arohan_ppg_cvd.models.multimodal_schema import (
    ClinicalLabBiomarkers,
    ECGModalityData,
    IMUModalityData,
    ModalityProvenance,
    MultimodalPatientRecord,
    PPGModalityData,
    ResearchInsightsModality,
    SleepModalityData,
    VitalsModalityData,
)
from arohan_ppg_cvd.preprocessing.sqi import compute_motion_metrics, evaluate_motion_aware_quality


DEFAULT_MODALITY_PRIORS: Dict[str, float] = {
    "ppg": 0.40,
    "ecg": 0.25,
    "imu": 0.10,
    "sleep": 0.15,
    "vitals": 0.10,
}

MEASURED_BP_ORIGINS = {"measured", "measured_cuff", "measured_cnap", "external_supplied"}


class GatedMultimodalFusionEngine:
    """Quality-gated late fusion coordinator producing a separate research assessment."""

    VERSION = "stage4_gated_late_fusion_v1"

    def __init__(self, prior_weights: Optional[Dict[str, float]] = None):
        priors = dict(DEFAULT_MODALITY_PRIORS)
        if prior_weights:
            priors.update(prior_weights)
        tot = sum(max(0.0, v) for v in priors.values())
        self.prior_weights = {k: (max(0.0, v) / tot if tot > 0 else 0.0) for k, v in priors.items()}

    @staticmethod
    def _score_ppg(ppg: Optional[PPGModalityData], imu: Optional[IMUModalityData]) -> Dict[str, Any]:
        if ppg is None or not ppg.provenance.available:
            return {
                "status": "UNAVAILABLE",
                "available": False,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "PPG modality not supplied.",
            }

        prob = ppg.baseline_cvd_risk_prob
        if prob is None or not np.isfinite(prob):
            return {
                "status": "GATED_OUT_NO_BASELINE_PROB",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "Baseline PPG probability unavailable; gated out.",
            }

        q_opt = float(np.clip(ppg.provenance.quality_score, 0.0, 1.0))
        if not ppg.provenance.quality_acceptable or q_opt <= 0.0:
            return {
                "status": "GATED_OUT_LOW_QUALITY",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": (
                    f"Optical PPG failed SQI gate (pSQI={ppg.pSQI}, kSQI={ppg.kSQI}); "
                    "prevented from influencing multimodal fusion."
                ),
            }

        # Apply IMU motion attenuation if co-occurring IMU indicates vigorous movement
        status = "ACTIVE"
        eff_q = q_opt
        note = f"Baseline PPG P(CVD)={prob:.3f} passed optical SQI (q={q_opt:.2f})."
        if imu is not None and imu.provenance.available and imu.acc_dyn_rms_g is not None:
            m_score = float(np.clip(imu.motion_sqi_score if imu.motion_sqi_score is not None else 1.0, 0.0, 1.0))
            if imu.acc_dyn_rms_g > 0.25 or not imu.provenance.quality_acceptable:
                return {
                    "status": "GATED_OUT_MOTION_CORRUPTED",
                    "available": True,
                    "quality_acceptable": False,
                    "quality_score": 0.0,
                    "subscore": None,
                    "explanation": (
                        f"PPG gated out due to high co-occurring motion "
                        f"(acc_dyn_rms={imu.acc_dyn_rms_g:.3f}g, regime={imu.motion_regime})."
                    ),
                }
            if imu.acc_dyn_rms_g > 0.15:
                eff_q = round(q_opt * m_score, 4)
                status = "DOWNWEIGHTED_MOTION"
                note += f" Downweighted by motion score={m_score:.2f} ({imu.motion_regime})."

        return {
            "status": status,
            "available": True,
            "quality_acceptable": True,
            "quality_score": eff_q,
            "subscore": float(np.clip(prob, 0.0, 1.0)),
            "explanation": note,
        }

    @staticmethod
    def _score_ecg(ecg: Optional[ECGModalityData]) -> Dict[str, Any]:
        if ecg is None or not ecg.provenance.available:
            return {
                "status": "UNAVAILABLE",
                "available": False,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "ECG modality not supplied.",
            }
        if not ecg.provenance.quality_acceptable or ecg.provenance.quality_score <= 0.0:
            return {
                "status": "GATED_OUT_LOW_QUALITY",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "ECG failed R-peak/signal quality gate.",
            }

        # Derive bounded physiological strain indicator from ECG HRV + PAT if available
        components = []
        notes = []
        if ecg.rmssd_ms is not None and np.isfinite(ecg.rmssd_ms):
            # Very low HRV (< 20ms) or irregular AFib-like variability (> 120ms) increases strain score
            if ecg.rmssd_ms < 25.0:
                hrv_risk = float(np.clip((35.0 - ecg.rmssd_ms) / 30.0, 0.1, 0.85))
            elif ecg.rmssd_ms > 120.0:
                hrv_risk = float(np.clip((ecg.rmssd_ms - 100.0) / 100.0, 0.3, 0.80))
            else:
                hrv_risk = 0.20
            components.append(hrv_risk)
            notes.append(f"ECG RMSSD={ecg.rmssd_ms:.1f}ms")

        if ecg.pat_foot_ms is not None and np.isfinite(ecg.pat_foot_ms):
            # Shorter PAT (< 180ms) aligns with higher vascular stiffness / SBP; longer (> 300ms) with prolonged ejection
            if ecg.pat_foot_ms < 190.0:
                pat_risk = float(np.clip((210.0 - ecg.pat_foot_ms) / 100.0, 0.15, 0.80))
            elif ecg.pat_foot_ms > 295.0:
                pat_risk = float(np.clip((ecg.pat_foot_ms - 275.0) / 80.0, 0.25, 0.75))
            else:
                pat_risk = 0.25
            components.append(pat_risk)
            notes.append(f"PAT={ecg.pat_foot_ms:.1f}ms")

        if not components:
            return {
                "status": "GATED_OUT_NO_FEATURES",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "ECG present but lacked valid HRV or PAT metrics.",
            }

        subscore = float(np.clip(np.mean(components), 0.0, 1.0))
        return {
            "status": "ACTIVE",
            "available": True,
            "quality_acceptable": True,
            "quality_score": float(np.clip(ecg.provenance.quality_score, 0.0, 1.0)),
            "subscore": subscore,
            "explanation": f"ECG physiological contribution ({', '.join(notes)}) -> subscore={subscore:.3f}.",
        }

    @staticmethod
    def _score_imu(imu: Optional[IMUModalityData]) -> Dict[str, Any]:
        if imu is None or not imu.provenance.available:
            return {
                "status": "UNAVAILABLE",
                "available": False,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "IMU accelerometer/gyroscope not supplied.",
            }
        m_score = float(np.clip(imu.motion_sqi_score if imu.motion_sqi_score is not None else imu.provenance.quality_score, 0.0, 1.0))
        if not imu.provenance.quality_acceptable or m_score <= 0.15:
            return {
                "status": "GATED_OUT_HIGH_MOTION",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": (
                    f"IMU detected vigorous movement ({imu.motion_regime}, acc_rms={imu.acc_dyn_rms_g}g); "
                    "motion reliability too low to contribute positive confidence."
                ),
            }
        # Low resting motion acts as a stabilizing reliability modifier (low risk uncertainty)
        reliability = imu.hr_reliability_within_5bpm_prob if imu.hr_reliability_within_5bpm_prob is not None else m_score
        subscore = float(np.clip(0.35 * (1.0 - reliability) + 0.15, 0.10, 0.60))
        return {
            "status": "ACTIVE",
            "available": True,
            "quality_acceptable": True,
            "quality_score": round(m_score, 4),
            "subscore": subscore,
            "explanation": (
                f"IMU regime={imu.motion_regime} (acc_rms={imu.acc_dyn_rms_g}g, "
                f"reliability={reliability:.2f}) stabilizes stationary assessment."
            ),
        }

    @staticmethod
    def _score_sleep(sleep: Optional[SleepModalityData]) -> Dict[str, Any]:
        if sleep is None or not sleep.provenance.available:
            return {
                "status": "UNAVAILABLE",
                "available": False,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "Longitudinal sleep/recovery modality not supplied.",
            }
        if not sleep.passes_adherence_gate or not sleep.provenance.quality_acceptable:
            return {
                "status": "GATED_OUT_LOW_ADHERENCE",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": (
                    f"Sleep data failed minimum wear-adherence gate (days={sleep.adherence_days}); "
                    "excluded from fusion."
                ),
            }

        parts = []
        notes = []
        if sleep.sleep_efficiency_pct is not None and np.isfinite(sleep.sleep_efficiency_pct):
            eff_strain = float(np.clip((92.0 - sleep.sleep_efficiency_pct) / 40.0, 0.10, 0.85))
            parts.append(eff_strain)
            notes.append(f"SleepEff={sleep.sleep_efficiency_pct:.1f}%")
        if sleep.nocturnal_rmssd_ms is not None and np.isfinite(sleep.nocturnal_rmssd_ms) and sleep.nocturnal_rmssd_ms > 0:
            hrv_strain = float(np.clip((50.0 - sleep.nocturnal_rmssd_ms) / 40.0, 0.15, 0.80))
            parts.append(hrv_strain)
            notes.append(f"NocturnalRMSSD={sleep.nocturnal_rmssd_ms:.1f}ms")

        if not parts:
            return {
                "status": "GATED_OUT_MISSING_METRICS",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "Sleep modality lacks non-sentinel efficiency or RMSSD values.",
            }

        subscore = float(np.clip(np.mean(parts), 0.0, 1.0))
        q_val = float(np.clip(sleep.provenance.quality_score, 0.0, 1.0))
        return {
            "status": "ACTIVE",
            "available": True,
            "quality_acceptable": True,
            "quality_score": q_val,
            "subscore": subscore,
            "explanation": f"Recovery/sleep context ({', '.join(notes)}; non-diagnostic modifier) -> subscore={subscore:.3f}.",
        }

    @staticmethod
    def _score_vitals(vitals: Optional[VitalsModalityData], labs: Optional[ClinicalLabBiomarkers]) -> Dict[str, Any]:
        has_measured_bp = (
            vitals is not None
            and vitals.provenance.available
            and vitals.systolic_bp_mmhg is not None
            and vitals.bp_origin in MEASURED_BP_ORIGINS
        )
        has_labs_bp = labs is not None and labs.systolic_bp_mmhg is not None and labs.has_any_measured_values()

        if vitals is not None and vitals.bp_origin == "experimental_estimate" and not has_labs_bp:
            return {
                "status": "GATED_OUT_EXPERIMENTAL_ONLY",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": (
                    "Only experimental PAT/PTT blood pressure estimate is present (not clinically validated); "
                    "gated out of quantitative vitals weighting."
                ),
            }

        if not has_measured_bp and not has_labs_bp:
            return {
                "status": "UNAVAILABLE",
                "available": False,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "Measured cuff BP / clinical vitals not supplied.",
            }

        sbp = vitals.systolic_bp_mmhg if has_measured_bp else labs.systolic_bp_mmhg
        dbp = (vitals.diastolic_bp_mmhg if has_measured_bp else labs.diastolic_bp_mmhg) or 80.0
        parts = []
        notes = []
        if sbp is not None and np.isfinite(sbp):
            # Risk rises smoothly across prehypertension -> stage 2 hypertension (115 to 160 mmHg)
            sbp_risk = float(np.clip((sbp - 110.0) / 55.0, 0.10, 0.95))
            dbp_risk = float(np.clip((dbp - 70.0) / 35.0, 0.10, 0.90))
            parts.append(0.65 * sbp_risk + 0.35 * dbp_risk)
            notes.append(f"MeasuredBP={sbp:.0f}/{dbp:.0f} mmHg")

        if vitals is not None and vitals.spo2_pct is not None and np.isfinite(vitals.spo2_pct):
            spo2_risk = 0.80 if vitals.spo2_pct < 92.0 else (0.45 if vitals.spo2_pct < 95.0 else 0.15)
            parts.append(spo2_risk)
            notes.append(f"SpO2={vitals.spo2_pct:.1f}%")

        if not parts:
            return {
                "status": "GATED_OUT_MISSING_METRICS",
                "available": True,
                "quality_acceptable": False,
                "quality_score": 0.0,
                "subscore": None,
                "explanation": "Vitals marked present but lacked finite measured BP or SpO2 values.",
            }

        q_val = float(np.clip(vitals.provenance.quality_score, 0.0, 1.0)) if vitals is not None else 0.90
        subscore = float(np.clip(np.mean(parts), 0.0, 1.0))
        return {
            "status": "ACTIVE",
            "available": True,
            "quality_acceptable": True,
            "quality_score": q_val,
            "subscore": subscore,
            "explanation": f"Measured vitals ({', '.join(notes)}) -> subscore={subscore:.3f}.",
        }

    def assess(
        self,
        record: MultimodalPatientRecord,
        original_ppg_prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compute separate quality-gated multimodal research assessment without altering baseline."""
        baseline_pred = dict(original_ppg_prediction) if original_ppg_prediction is not None else {}
        if not baseline_pred and record.ppg_modality is not None and record.ppg_modality.baseline_cvd_risk_prob is not None:
            p0 = float(record.ppg_modality.baseline_cvd_risk_prob)
            baseline_pred = {
                "is_available": True,
                "probability_cvd": round(p0, 4),
                "probability_healthy": round(1.0 - p0, 4),
                "risk_tier": record.ppg_modality.baseline_risk_tier or "Baseline PPG Output",
            }

        # Synchronize baseline PPG probability into ppg_modality if omitted
        if record.ppg_modality is not None and record.ppg_modality.baseline_cvd_risk_prob is None:
            if baseline_pred.get("is_available") and baseline_pred.get("probability_cvd") is not None:
                record.ppg_modality.baseline_cvd_risk_prob = float(baseline_pred["probability_cvd"])

        # Evaluate each modality gate independently
        scored = {
            "ppg": self._score_ppg(record.ppg_modality, record.imu_modality),
            "ecg": self._score_ecg(record.ecg_modality),
            "imu": self._score_imu(record.imu_modality),
            "sleep": self._score_sleep(record.sleep_modality),
            "vitals": self._score_vitals(record.vitals_modality, record.clinical_labs),
        }

        avail_map = record.get_modality_availability()
        raw_weights: Dict[str, float] = {}
        warnings: List[str] = []

        for m_name, res in scored.items():
            prior = self.prior_weights.get(m_name, 0.0)
            if res["available"] and res["quality_acceptable"] and res["subscore"] is not None:
                raw_weights[m_name] = prior * float(res["quality_score"])
            else:
                raw_weights[m_name] = 0.0
                if res["status"] != "UNAVAILABLE":
                    warnings.append(f"{m_name.upper()} ({res['status']}): {res['explanation']}")
                else:
                    warnings.append(f"{m_name.upper()} unavailable: not supplied (not fabricated).")

        # Explicit research caveat warnings
        if record.research_insights is not None:
            if record.research_insights.ptt_vascular_insight is not None:
                warnings.append(
                    "Experimental Estimate Notice (PTT): PAT/PTT-based blood pressure is an uncalibrated "
                    "research estimate (Stage 3 SBP R2 < 0) and is NOT treated as a cuff BP measurement."
                )
            if record.research_insights.auricle_hf_insight is not None:
                warnings.append(
                    "Cohort Confounding Notice (Auricle): Auricle HF insight derives from a small N=70 "
                    "research cohort (HC mean age 27.4y vs HFC 51.2y) and is NOT a clinical HF diagnosis."
                )
            if record.research_insights.lifesnaps_lifestyle_insight is not None:
                warnings.append(
                    "Wellness Scope Notice (LifeSnaps): Sleep/activity patterns reflect behavioral wellness "
                    "trends only, NOT cardiovascular disease diagnoses."
                )

        weight_sum = sum(raw_weights.values())
        normalized_weights = {
            m: (round(w / weight_sum, 4) if weight_sum > 1e-12 else 0.0)
            for m, w in raw_weights.items()
        }

        contributing = [m for m, w in normalized_weights.items() if w > 0.0]

        modality_breakdown: Dict[str, Any] = {}
        for m_name, res in scored.items():
            prov_info = avail_map.get(m_name, {})
            modality_breakdown[m_name] = {
                "status": res["status"],
                "available": res["available"],
                "quality_acceptable": res["quality_acceptable"],
                "quality_score": round(float(res["quality_score"]), 4),
                "raw_subscore": round(float(res["subscore"]), 4) if res["subscore"] is not None else None,
                "effective_weight": normalized_weights[m_name],
                "prior_weight": round(self.prior_weights[m_name], 4),
                "source_dataset": prov_info.get("source_dataset"),
                "timestamp_iso": prov_info.get("timestamp_iso"),
                "value_origin": prov_info.get("value_origin"),
                "unit": prov_info.get("unit"),
                "explanation": res["explanation"],
            }

        base_prob = baseline_pred.get("probability_cvd")
        if weight_sum <= 1e-12:
            assessment = {
                "available": False,
                "status": "insufficient_valid_modalities",
                "research_probability": None,
                "research_risk_score": None,
                "research_risk_tier": "Insufficient Valid Modalities",
                "delta_vs_original_ppg": None,
                "generation_explanation": (
                    "All supplied modalities failed quality gating or were unavailable; "
                    "refusing to fabricate a multimodal risk estimate."
                ),
            }
        else:
            fused_prob = float(
                sum(
                    normalized_weights[m] * float(scored[m]["subscore"])
                    for m in contributing
                )
            )
            fused_prob = float(np.clip(fused_prob, 0.0, 1.0))
            fused_score = int(round(fused_prob * 100.0))
            if fused_prob >= 0.60:
                tier = "Elevated Research Multimodal Strain Pattern"
            elif fused_prob >= 0.35:
                tier = "Moderate Research Multimodal Pattern"
            else:
                tier = "Low Research Multimodal Strain Pattern"

            delta = round(fused_prob - float(base_prob), 4) if base_prob is not None else None
            contrib_desc = ", ".join(f"{m.upper()} ({normalized_weights[m]*100:.1f}%)" for m in contributing)
            assessment = {
                "available": True,
                "status": "assessed",
                "research_probability": round(fused_prob, 4),
                "research_risk_score": fused_score,
                "research_risk_tier": tier,
                "delta_vs_original_ppg": delta,
                "generation_explanation": (
                    f"Gated late fusion combined {len(contributing)} quality-passing modalities "
                    f"[{contrib_desc}] using quality-scaled prior renormalization."
                ),
            }

        return {
            "engine_version": self.VERSION,
            "original_ppg_baseline": {
                "is_available": bool(baseline_pred.get("is_available", base_prob is not None)),
                "probability_cvd": base_prob,
                "risk_score": int(round(float(base_prob) * 100)) if base_prob is not None else None,
                "risk_tier": baseline_pred.get("risk_tier", "N/A"),
                "model_provenance": "models/clinical_cvd_model.joblib (Preserved Baseline — Unmodified)",
            },
            "multimodal_research_assessment": assessment,
            "contributing_modalities": contributing,
            "effective_weights": normalized_weights,
            "modality_breakdown": modality_breakdown,
            "research_insights": record.research_insights.to_dict() if record.research_insights else None,
            "missing_and_unreliable_warnings": warnings,
            "clinical_disclaimer": (
                "SEPARATE RESEARCH ASSESSMENT: Generated by Stage 4 quality-gated late fusion. "
                "Does NOT replace Arohan's baseline PPG screening model and is NOT a clinical diagnosis."
            ),
        }


def build_stage4_patient_record(
    patient_id: str,
    ppg_features: Dict[str, Any],
    waveform_embedding_32d: np.ndarray,
    baseline_prediction: Optional[Dict[str, Any]] = None,
    sampling_rate_hz: float = 30.0,
    source_dataset: str = "single_channel_ppg_upload",
    value_origin: str = "measured",
    timestamp_iso: Optional[str] = None,
    ppg_signal: Optional[np.ndarray] = None,
    accel: Optional[np.ndarray] = None,
    gyro: Optional[np.ndarray] = None,
    fs_imu: Optional[float] = None,
    ecg_metrics: Optional[Dict[str, Any]] = None,
    sleep_metrics: Optional[Dict[str, Any]] = None,
    vitals_metrics: Optional[Dict[str, Any]] = None,
    research_insights: Optional[ResearchInsightsModality] = None,
    age: Optional[float] = None,
    sex: Optional[str] = None,
    bmi: Optional[float] = None,
) -> MultimodalPatientRecord:
    """Build a provenance-complete Stage 4 MultimodalPatientRecord without fabricating missing data."""
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
    feats = ppg_features or {}
    base = baseline_prediction or {}

    # 1. PPG Modality + Optional Motion-Aware SQI Evaluation
    psqi = float(feats.get("pSQI", 0.0)) if feats.get("pSQI") is not None else 0.0
    ksqi = float(feats.get("kSQI", 0.0)) if feats.get("kSQI") is not None else 0.0
    opt_ok = bool(feats.get("is_acceptable", 0.0) == 1.0)
    ppg_q_score = float(np.clip(0.65 * psqi + 0.35 * min(ksqi / 3.0, 1.0), 0.0, 1.0)) if opt_ok else 0.0

    imu_mod: Optional[IMUModalityData] = None
    if accel is not None or gyro is not None:
        imu_fs = fs_imu or sampling_rate_hz
        mot = compute_motion_metrics(accel=accel, gyro=gyro, fs_imu=imu_fs, acc_units="auto")
        if ppg_signal is not None:
            mot_ok, mot_details = evaluate_motion_aware_quality(
                ppg_signal, fs=sampling_rate_hz, accel=accel, gyro=gyro, fs_imu=imu_fs
            )
            coherence = mot_details.get("ppg_acc_spectral_coherence", 0.0)
            mot_acceptable = bool(mot_details.get("motion_acceptable", 0.0) == 1.0)
        else:
            coherence = None
            mot_acceptable = mot["acc_dyn_rms_g"] <= 0.15

        imu_mod = IMUModalityData(
            acc_dyn_rms_g=mot["acc_dyn_rms_g"],
            gyro_rms_dps=mot["gyro_rms_dps"] if gyro is not None else None,
            motion_regime=mot["motion_regime"],
            motion_sqi_score=mot["motion_sqi_score"],
            ppg_acc_spectral_coherence=coherence,
            hr_reliability_within_5bpm_prob=mot["motion_sqi_score"],
            provenance=ModalityProvenance(
                modality_name="imu",
                available=True,
                value_origin=value_origin,
                source_dataset=source_dataset,
                timestamp_iso=ts,
                sampling_rate_hz=imu_fs,
                unit="g / deg/s",
                quality_acceptable=mot_acceptable,
                quality_score=float(mot["motion_sqi_score"]),
                notes=f"Regime={mot['motion_regime']}",
            ),
        )

    ppg_mod = PPGModalityData(
        heart_rate_bpm=feats.get("hr_bpm"),
        rmssd_ms=feats.get("rmssd_ms"),
        sdnn_ms=feats.get("sdnn_ms"),
        apg_aging_index=feats.get("mean_apg_aging_index"),
        pw50=feats.get("mean_pw50"),
        crest_time_ratio=feats.get("mean_crest_time_ratio"),
        augmentation_index=feats.get("mean_augmentation_index"),
        reflection_index=feats.get("mean_reflection_index"),
        perfusion_index=feats.get("perfusion_index"),
        sSQI=feats.get("sSQI"),
        kSQI=feats.get("kSQI"),
        pSQI=feats.get("pSQI"),
        baseline_cvd_risk_prob=base.get("probability_cvd"),
        baseline_risk_tier=base.get("risk_tier"),
        provenance=ModalityProvenance(
            modality_name="ppg",
            available=bool(feats),
            value_origin=value_origin,
            source_dataset=source_dataset,
            timestamp_iso=ts,
            sampling_rate_hz=sampling_rate_hz,
            unit="a.u./BPM/ms",
            quality_acceptable=opt_ok,
            quality_score=ppg_q_score,
            notes="Optical PPG waveform + 75-D feature extraction",
        ),
    )

    # 2. Optional ECG Modality
    ecg_mod: Optional[ECGModalityData] = None
    if ecg_metrics is not None:
        rpk = ecg_metrics.get("rpeak_count")
        ecg_ok = bool(ecg_metrics.get("quality_acceptable", (rpk or 0) >= 5))
        ecg_q = float(ecg_metrics.get("quality_score", 0.90 if ecg_ok else 0.0))
        ecg_mod = ECGModalityData(
            heart_rate_bpm=ecg_metrics.get("heart_rate_bpm"),
            rpeak_count=rpk,
            rmssd_ms=ecg_metrics.get("rmssd_ms"),
            sdnn_ms=ecg_metrics.get("sdnn_ms"),
            pat_foot_ms=ecg_metrics.get("pat_foot_ms"),
            pat_peak_ms=ecg_metrics.get("pat_peak_ms"),
            ptt_local_ms=ecg_metrics.get("ptt_local_ms"),
            provenance=ModalityProvenance(
                modality_name="ecg",
                available=True,
                value_origin=ecg_metrics.get("value_origin", value_origin),
                source_dataset=ecg_metrics.get("source_dataset", source_dataset),
                timestamp_iso=ecg_metrics.get("timestamp_iso", ts),
                sampling_rate_hz=ecg_metrics.get("sampling_rate_hz"),
                unit="mV/ms/BPM",
                quality_acceptable=ecg_ok,
                quality_score=ecg_q,
                notes=ecg_metrics.get("notes", "ECG R-peak & PAT/HRV metrics"),
            ),
        )

    # 3. Optional Sleep Modality
    sleep_mod: Optional[SleepModalityData] = None
    if sleep_metrics is not None:
        adh_ok = bool(sleep_metrics.get("passes_adherence_gate", False))
        sleep_q = float(sleep_metrics.get("quality_score", 0.85 if adh_ok else 0.0))
        sleep_mod = SleepModalityData(
            sleep_duration_hours=sleep_metrics.get("sleep_duration_hours"),
            sleep_efficiency_pct=sleep_metrics.get("sleep_efficiency_pct"),
            sleep_deep_ratio=sleep_metrics.get("sleep_deep_ratio"),
            sleep_rem_ratio=sleep_metrics.get("sleep_rem_ratio"),
            nocturnal_rmssd_ms=sleep_metrics.get("nocturnal_rmssd_ms"),
            nrem_hr_bpm=sleep_metrics.get("nrem_hr_bpm"),
            adherence_days=sleep_metrics.get("adherence_days"),
            passes_adherence_gate=adh_ok,
            lifestyle_phenotype_cluster=sleep_metrics.get("lifestyle_phenotype_cluster"),
            provenance=ModalityProvenance(
                modality_name="sleep",
                available=True,
                value_origin=sleep_metrics.get("value_origin", "measured"),
                source_dataset=sleep_metrics.get("source_dataset", "lifesnaps"),
                timestamp_iso=sleep_metrics.get("timestamp_iso", ts),
                sampling_rate_hz=None,
                unit="hours/%/ms",
                quality_acceptable=adh_ok,
                quality_score=sleep_q,
                notes="Longitudinal wearable sleep/recovery summary (non-diagnostic)",
            ),
        )

    # 4. Optional Vitals Modality
    vitals_mod: Optional[VitalsModalityData] = None
    labs_obj: Optional[ClinicalLabBiomarkers] = None
    if vitals_metrics is not None:
        bp_orig = vitals_metrics.get("bp_origin", "unavailable")
        v_ok = bool(vitals_metrics.get("quality_acceptable", bp_orig in MEASURED_BP_ORIGINS))
        v_q = float(vitals_metrics.get("quality_score", 0.90 if v_ok else 0.0))
        vitals_mod = VitalsModalityData(
            systolic_bp_mmhg=vitals_metrics.get("systolic_bp_mmhg"),
            diastolic_bp_mmhg=vitals_metrics.get("diastolic_bp_mmhg"),
            bp_origin=bp_orig,
            spo2_pct=vitals_metrics.get("spo2_pct"),
            respiratory_rate_bpm=vitals_metrics.get("respiratory_rate_bpm"),
            temperature_c=vitals_metrics.get("temperature_c"),
            contact_pressure_raw=vitals_metrics.get("contact_pressure_raw"),
            provenance=ModalityProvenance(
                modality_name="vitals",
                available=True,
                value_origin=bp_orig,
                source_dataset=vitals_metrics.get("source_dataset", source_dataset),
                timestamp_iso=vitals_metrics.get("timestamp_iso", ts),
                sampling_rate_hz=vitals_metrics.get("sampling_rate_hz"),
                unit="mmHg/%/C",
                quality_acceptable=v_ok,
                quality_score=v_q,
                notes=f"bp_origin={bp_orig}",
            ),
        )
        if bp_orig in MEASURED_BP_ORIGINS:
            labs_obj = ClinicalLabBiomarkers(
                systolic_bp_mmhg=vitals_metrics.get("systolic_bp_mmhg"),
                diastolic_bp_mmhg=vitals_metrics.get("diastolic_bp_mmhg"),
            )

    numeric_feats = [float(v) for v in feats.values() if isinstance(v, (int, float, np.floating))]
    struct_vec = np.array(numeric_feats[:75], dtype=np.float32) if numeric_feats else np.zeros(75, dtype=np.float32)

    return MultimodalPatientRecord(
        patient_id=patient_id,
        age=age,
        sex=sex,
        bmi=bmi,
        wearable_ppg_features=struct_vec,
        wearable_waveform_embedding=np.asarray(waveform_embedding_32d, dtype=np.float32).flatten(),
        clinical_labs=labs_obj,
        metadata={
            "sampling_rate": sampling_rate_hz,
            "source": source_dataset,
            "value_origin": value_origin,
            "timestamp_iso": ts,
        },
        ppg_modality=ppg_mod,
        ecg_modality=ecg_mod,
        imu_modality=imu_mod,
        sleep_modality=sleep_mod,
        vitals_modality=vitals_mod,
        research_insights=research_insights,
    )


class Stage3ResearchBridge:
    """Connects isolated Stage 3 cohort modules to Stage 4 ResearchInsightsModality.

    Strictly enforces cohort boundary isolation: never combines participants across
    Auricle, Pulse Transit Time, LifeSnaps, and PPG-DaLiA, and preserves all
    confounding, experimental-estimate, and non-diagnostic scope tags.
    """

    @staticmethod
    def build_auricle_insight(
        experiment_summary: Optional[Dict[str, Any]] = None,
        subject_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Package Auricle HF vs. Healthy research context without claiming diagnosis."""
        exps = (experiment_summary or {}).get("experiments", {})
        mm_subj = exps.get("multimodal_physiology_rf", {}).get("subject_level", {})
        ppg_subj = exps.get("ppg_only_noninvasive", {}).get("subject_level", {})
        demo_subj = exps.get("confounder_demographics_only", {}).get("subject_level", {})
        resid_subj = exps.get("multimodal_physiology_age_sex_residualized", {}).get("subject_level", {})
        age_matched = exps.get("age_matched_multimodal_rf", {}).get("subject_level", {})
        return {
            "source_cohort": "physionet_auricle_v1.0.0",
            "cohort_isolated": True,
            "clinical_scope": "research_only_not_diagnostic",
            "confounding_warning": (
                "HC mean age 27.4y vs HFC 51.2y; demographics-only AUROC="
                f"{demo_subj.get('roc_auc', 0.856)} vs residualized multimodal AUROC="
                f"{resid_subj.get('roc_auc', 0.728)}."
            ),
            "benchmarks": {
                "ppg_only_subject_auroc": ppg_subj.get("roc_auc"),
                "multimodal_subject_auroc": mm_subj.get("roc_auc"),
                "age_sex_residualized_subject_auroc": resid_subj.get("roc_auc"),
                "age_matched_subject_auroc": age_matched.get("roc_auc"),
            },
            "subject_observation": subject_features or {},
        }

    @staticmethod
    def build_ptt_insight(
        experiment_summary: Optional[Dict[str, Any]] = None,
        subject_vascular_metrics: Optional[Dict[str, Any]] = None,
        experimental_sbp_mmhg: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Package Pulse Transit Time PAT/PTT vascular timing & experimental BP caveats."""
        bp_exps = (experiment_summary or {}).get("bp_experiments", {})
        sit_rf = bp_exps.get("sit_only_bp_sys_interp_vascular_rf", {}).get("subject_level", {})
        sit_mean = bp_exps.get("sit_only_bp_sys_interp_mean_baseline", {}).get("subject_level", {})
        within = (experiment_summary or {}).get("within_record_delta_sbp_vs_delta_pat_corr", {})
        return {
            "source_cohort": "pulse_transit_time_ppg_v1.1.0",
            "cohort_isolated": True,
            "bp_provenance": "experimental_estimate",
            "clinically_validated": False,
            "experimental_sbp_estimate_mmhg": experimental_sbp_mmhg,
            "benchmarks": {
                "sit_sbp_vascular_rf_mae": sit_rf.get("mae"),
                "sit_sbp_vascular_rf_r2": sit_rf.get("r2"),
                "sit_sbp_mean_baseline_mae": sit_mean.get("mae"),
                "within_record_delta_pat_sbp_r": within.get("pearson_r"),
            },
            "subject_vascular_metrics": subject_vascular_metrics or {},
            "limitation_note": (
                "Cross-subject uncalibrated PAT/PTT BP regression did not beat mean baseline "
                "in resting Stage 3 CV (R2 < 0); strictly experimental, excluded from clinical vitals."
            ),
        }

    @staticmethod
    def build_lifesnaps_insight(
        experiment_summary: Optional[Dict[str, Any]] = None,
        participant_sleep_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Package LifeSnaps longitudinal sleep/activity/HRV insight (non-diagnostic)."""
        audit = (experiment_summary or {}).get("missingness_audit", {})
        hr_ridge = (experiment_summary or {}).get("next_day_resting_hr_ridge", {}).get("subject_level", {})
        return {
            "source_cohort": "lifesnaps_fitbit_sense",
            "cohort_isolated": True,
            "clinical_scope": "longitudinal_lifestyle_wellness_only_no_cvd_labels",
            "zero_sentinel_masking_applied": True,
            "benchmarks": {
                "next_day_rhr_ridge_mae_bpm": hr_ridge.get("mae"),
                "next_day_rhr_ridge_r2": hr_ridge.get("r2"),
                "missingness_summary": audit.get("zero_sentinel_rates_pct", {}),
            },
            "participant_summary": participant_sleep_metrics or {},
        }

    @staticmethod
    def build_dalia_insight(
        experiment_summary: Optional[Dict[str, Any]] = None,
        motion_reliability_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Package PPG-DaLiA motion-aware PPG quality & ECG-benchmarked reliability."""
        rel_loso = (experiment_summary or {}).get("hr_reliability_loso_rf", {})
        opt_loso = (experiment_summary or {}).get("hr_reliability_optical_only_baseline", {})
        curves = (experiment_summary or {}).get("motion_reliability_curves", {})
        return {
            "source_cohort": "ppg_dalia_empatica_e4",
            "cohort_isolated": True,
            "clinical_scope": "motion_sqi_hr_prv_reliability_only",
            "benchmarks": {
                "motion_aware_hr_reliability_auroc": rel_loso.get("roc_auc"),
                "optical_only_hr_reliability_auroc": opt_loso.get("roc_auc"),
                "motion_reliability_curves": curves,
            },
            "window_reliability": motion_reliability_metrics or {},
        }

    @classmethod
    def from_stage3_report(
        cls,
        stage3_results: Dict[str, Any],
        include_sources: Optional[List[str]] = None,
    ) -> ResearchInsightsModality:
        """Assemble isolated Stage 3 cohort insights from a precomputed benchmark dict."""
        selected = set(include_sources or ["auricle", "ptt", "lifesnaps", "ppg_dalia"])
        return ResearchInsightsModality(
            auricle_hf_insight=(
                cls.build_auricle_insight(stage3_results.get("auricle"))
                if "auricle" in selected and "auricle" in stage3_results
                else None
            ),
            ptt_vascular_insight=(
                cls.build_ptt_insight(stage3_results.get("pulse_transit_time"))
                if ("ptt" in selected or "pulse_transit_time" in selected)
                and "pulse_transit_time" in stage3_results
                else None
            ),
            lifesnaps_lifestyle_insight=(
                cls.build_lifesnaps_insight(stage3_results.get("lifesnaps"))
                if "lifesnaps" in selected and "lifesnaps" in stage3_results
                else None
            ),
            dalia_reliability_insight=(
                cls.build_dalia_insight(stage3_results.get("ppg_dalia"))
                if ("ppg_dalia" in selected or "dalia" in selected)
                and "ppg_dalia" in stage3_results
                else None
            ),
        )

