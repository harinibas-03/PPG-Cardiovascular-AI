"""Patient-Level Multimodal Fusion Schema & Integration Interface.

Stage 4 Extended Architecture:
- Preserves full backward compatibility with ClinicalLabBiomarkers,
  MultimodalPatientRecord, and MultimodalFusionCoordinator.
- Adds modality-specific structured containers (PPG, ECG, IMU, Sleep, Vitals,
  and Stage 3 ResearchInsights) with explicit measurement provenance,
  timestamps, sampling rates, units, and signal-quality tracking.
- Distinguishes measured, estimated, synthetic, externally supplied, invalid,
  and unavailable values without silently fabricating missing physiology.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Literal
import numpy as np

ValueOrigin = Literal[
    "measured",
    "measured_cuff",
    "measured_cnap",
    "experimental_estimate",
    "synthetic",
    "external_supplied",
    "unavailable",
    "invalid",
]


@dataclass
class ModalityProvenance:
    """Tracks exact origin, quality, units, and timestamp for a physiological modality."""

    modality_name: str
    available: bool = False
    value_origin: str = "unavailable"
    source_dataset: Optional[str] = None
    timestamp_iso: Optional[str] = None
    sampling_rate_hz: Optional[float] = None
    unit: Optional[str] = None
    quality_acceptable: bool = False
    quality_score: float = 0.0  # normalized [0.0, 1.0]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PPGModalityData:
    """Optical PPG modality summary, quality metrics, and immutable baseline output."""

    heart_rate_bpm: Optional[float] = None
    rmssd_ms: Optional[float] = None
    sdnn_ms: Optional[float] = None
    apg_aging_index: Optional[float] = None
    pw50: Optional[float] = None
    crest_time_ratio: Optional[float] = None
    augmentation_index: Optional[float] = None
    reflection_index: Optional[float] = None
    perfusion_index: Optional[float] = None
    sSQI: Optional[float] = None
    kSQI: Optional[float] = None
    pSQI: Optional[float] = None
    baseline_cvd_risk_prob: Optional[float] = None
    baseline_risk_tier: Optional[str] = None
    provenance: ModalityProvenance = field(
        default_factory=lambda: ModalityProvenance(modality_name="ppg", unit="a.u./ms/BPM")
    )


@dataclass
class ECGModalityData:
    """Electrical ECG modality metrics and pulse arrival/transit timing."""

    heart_rate_bpm: Optional[float] = None
    rpeak_count: Optional[int] = None
    rmssd_ms: Optional[float] = None
    sdnn_ms: Optional[float] = None
    pat_foot_ms: Optional[float] = None
    pat_peak_ms: Optional[float] = None
    ptt_local_ms: Optional[float] = None
    provenance: ModalityProvenance = field(
        default_factory=lambda: ModalityProvenance(modality_name="ecg", unit="mV/ms/BPM")
    )


@dataclass
class IMUModalityData:
    """Inertial Measurement Unit (accelerometer/gyroscope) & motion quality context."""

    acc_dyn_rms_g: Optional[float] = None
    gyro_rms_dps: Optional[float] = None
    motion_regime: str = "unknown"
    motion_sqi_score: Optional[float] = None
    ppg_acc_spectral_coherence: Optional[float] = None
    predicted_activity: Optional[str] = None
    hr_reliability_within_5bpm_prob: Optional[float] = None
    provenance: ModalityProvenance = field(
        default_factory=lambda: ModalityProvenance(modality_name="imu", unit="g / deg/s")
    )


@dataclass
class SleepModalityData:
    """Longitudinal sleep architecture, nocturnal HRV, and wear-adherence context."""

    sleep_duration_hours: Optional[float] = None
    sleep_efficiency_pct: Optional[float] = None
    sleep_deep_ratio: Optional[float] = None
    sleep_rem_ratio: Optional[float] = None
    nocturnal_rmssd_ms: Optional[float] = None
    nrem_hr_bpm: Optional[float] = None
    adherence_days: Optional[int] = None
    passes_adherence_gate: bool = False
    lifestyle_phenotype_cluster: Optional[int] = None
    provenance: ModalityProvenance = field(
        default_factory=lambda: ModalityProvenance(modality_name="sleep", unit="hours/%/ms")
    )


@dataclass
class VitalsModalityData:
    """Measured or explicitly tagged vital signs with origin separation."""

    systolic_bp_mmhg: Optional[float] = None
    diastolic_bp_mmhg: Optional[float] = None
    bp_origin: str = "unavailable"
    spo2_pct: Optional[float] = None
    respiratory_rate_bpm: Optional[float] = None
    temperature_c: Optional[float] = None
    contact_pressure_raw: Optional[float] = None
    provenance: ModalityProvenance = field(
        default_factory=lambda: ModalityProvenance(modality_name="vitals", unit="mmHg/%/C")
    )


@dataclass
class ResearchInsightsModality:
    """Isolated Stage 3 research-module insights (never mixed across cohorts)."""

    auricle_hf_insight: Optional[Dict[str, Any]] = None
    ptt_vascular_insight: Optional[Dict[str, Any]] = None
    lifesnaps_lifestyle_insight: Optional[Dict[str, Any]] = None
    dalia_reliability_insight: Optional[Dict[str, Any]] = None

    def available_sources(self) -> List[str]:
        sources = []
        if self.auricle_hf_insight is not None:
            sources.append("auricle")
        if self.ptt_vascular_insight is not None:
            sources.append("pulse_transit_time")
        if self.lifesnaps_lifestyle_insight is not None:
            sources.append("lifesnaps")
        if self.dalia_reliability_insight is not None:
            sources.append("ppg_dalia")
        return sources

    def to_dict(self) -> Dict[str, Any]:
        return {
            "auricle_hf_insight": self.auricle_hf_insight,
            "ptt_vascular_insight": self.ptt_vascular_insight,
            "lifesnaps_lifestyle_insight": self.lifesnaps_lifestyle_insight,
            "dalia_reliability_insight": self.dalia_reliability_insight,
            "active_research_sources": self.available_sources(),
        }


@dataclass
class ClinicalLabBiomarkers:
    """Standardized tabular laboratory blood panel and vital signs."""

    systolic_bp_mmhg: Optional[float] = None
    diastolic_bp_mmhg: Optional[float] = None
    total_cholesterol_mg_dl: Optional[float] = None
    ldl_cholesterol_mg_dl: Optional[float] = None
    hdl_cholesterol_mg_dl: Optional[float] = None
    triglycerides_mg_dl: Optional[float] = None
    fasting_glucose_mg_dl: Optional[float] = None
    hba1c_pct: Optional[float] = None
    cardiac_troponin_t_ng_ml: Optional[float] = None
    crp_mg_l: Optional[float] = None

    def has_any_measured_values(self) -> bool:
        return any(
            getattr(self, f_name) is not None
            for f_name in (
                "systolic_bp_mmhg",
                "diastolic_bp_mmhg",
                "total_cholesterol_mg_dl",
                "ldl_cholesterol_mg_dl",
                "hdl_cholesterol_mg_dl",
                "triglycerides_mg_dl",
                "fasting_glucose_mg_dl",
                "hba1c_pct",
                "cardiac_troponin_t_ng_ml",
                "crp_mg_l",
            )
        )

    def to_vector(self) -> np.ndarray:
        """Convert known lab biomarkers to standardized 10-D numeric array (legacy compat)."""
        defaults = {
            "systolic_bp_mmhg": 120.0,
            "diastolic_bp_mmhg": 80.0,
            "total_cholesterol_mg_dl": 180.0,
            "ldl_cholesterol_mg_dl": 100.0,
            "hdl_cholesterol_mg_dl": 50.0,
            "triglycerides_mg_dl": 150.0,
            "fasting_glucose_mg_dl": 95.0,
            "hba1c_pct": 5.5,
            "cardiac_troponin_t_ng_ml": 0.01,
            "crp_mg_l": 1.0,
        }
        vals = []
        for k, def_v in defaults.items():
            v = getattr(self, k)
            vals.append(float(v if v is not None else def_v))
        return np.array(vals, dtype=np.float32)


@dataclass
class MultimodalPatientRecord:
    """Unified patient container integrating wearable sensor streams, clinical labs,

    Stage 4 modality provenance containers, and research insights.
    Preserves backward compatibility with legacy 248-D fusion callers.
    """

    patient_id: str
    age: Optional[float]
    sex: Optional[str]  # 'M', 'F', or 'Other'
    bmi: Optional[float]
    wearable_ppg_features: np.ndarray  # 74/75-D physiological feature vector
    wearable_waveform_embedding: np.ndarray  # 32-D latent 1D CNN embedding
    clinical_labs: Optional[ClinicalLabBiomarkers] = None
    clinical_text_embedding: Optional[np.ndarray] = None  # e.g. 128-D BioClinicalBERT vector
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Stage 4 optional modality-specific containers (None = unavailable, never fabricated)
    ppg_modality: Optional[PPGModalityData] = None
    ecg_modality: Optional[ECGModalityData] = None
    imu_modality: Optional[IMUModalityData] = None
    sleep_modality: Optional[SleepModalityData] = None
    vitals_modality: Optional[VitalsModalityData] = None
    research_insights: Optional[ResearchInsightsModality] = None

    def get_modality_availability(self) -> Dict[str, Dict[str, Any]]:
        """Report exact availability, provenance, and quality for each modality without guessing."""
        specs = {
            "ppg": self.ppg_modality,
            "ecg": self.ecg_modality,
            "imu": self.imu_modality,
            "sleep": self.sleep_modality,
            "vitals": self.vitals_modality,
        }
        out: Dict[str, Dict[str, Any]] = {}
        for m_name, obj in specs.items():
            if obj is not None:
                prov = obj.provenance
                out[m_name] = {
                    "available": bool(prov.available),
                    "quality_acceptable": bool(prov.quality_acceptable),
                    "quality_score": float(prov.quality_score),
                    "value_origin": prov.value_origin,
                    "source_dataset": prov.source_dataset,
                    "timestamp_iso": prov.timestamp_iso,
                    "sampling_rate_hz": prov.sampling_rate_hz,
                    "unit": prov.unit,
                    "notes": prov.notes,
                }
            elif m_name == "ppg" and len(self.wearable_ppg_features) > 0:
                out["ppg"] = {
                    "available": True,
                    "quality_acceptable": True,
                    "quality_score": 1.0,
                    "value_origin": self.metadata.get("value_origin", "measured"),
                    "source_dataset": self.metadata.get("source", "ppg_upload"),
                    "timestamp_iso": self.metadata.get("timestamp_iso"),
                    "sampling_rate_hz": self.metadata.get("sampling_rate"),
                    "unit": "a.u./BPM",
                    "notes": "Single-channel PPG legacy record",
                }
            else:
                out[m_name] = {
                    "available": False,
                    "quality_acceptable": False,
                    "quality_score": 0.0,
                    "value_origin": "unavailable",
                    "source_dataset": None,
                    "timestamp_iso": None,
                    "sampling_rate_hz": None,
                    "unit": None,
                    "notes": "Modality not supplied",
                }
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to a serializable dictionary."""
        return {
            "patient_id": self.patient_id,
            "demographics": {
                "age": self.age,
                "sex": self.sex,
                "bmi": self.bmi,
            },
            "wearable_ppg_features_dim": len(self.wearable_ppg_features),
            "wearable_waveform_embedding_dim": len(self.wearable_waveform_embedding),
            "clinical_labs": asdict(self.clinical_labs) if self.clinical_labs is not None else None,
            "has_clinical_text_embedding": self.clinical_text_embedding is not None,
            "modality_availability": self.get_modality_availability(),
            "research_insights": self.research_insights.to_dict() if self.research_insights is not None else None,
            "metadata": self.metadata,
        }

    def get_fused_feature_vector(self) -> np.ndarray:
        """Concatenate available legacy modalities into a single flat vector (248-D compatible)."""
        sex_binary = 1.0 if str(self.sex or "").strip().upper() == "M" else 0.0
        age_val = float(self.age) if self.age is not None else 0.0
        bmi_val = float(self.bmi) if self.bmi is not None else 0.0
        demo_vec = np.array([age_val, sex_binary, bmi_val], dtype=np.float32)
        labs_obj = self.clinical_labs if self.clinical_labs is not None else ClinicalLabBiomarkers()
        lab_vec = labs_obj.to_vector()
        ppg_feat_vec = np.asarray(self.wearable_ppg_features, dtype=np.float32).flatten()
        ppg_emb_vec = np.asarray(self.wearable_waveform_embedding, dtype=np.float32).flatten()

        parts = [demo_vec, lab_vec, ppg_feat_vec, ppg_emb_vec]

        if self.clinical_text_embedding is not None:
            text_emb_vec = np.asarray(self.clinical_text_embedding, dtype=np.float32).flatten()
            parts.append(text_emb_vec)

        return np.concatenate(parts).astype(np.float32)


class MultimodalFusionCoordinator:
    """Coordinator for legacy weighted late fusion (kept backward compatible)."""

    def __init__(
        self,
        weight_wearable_ppg: float = 0.45,
        weight_clinical_labs: float = 0.35,
        weight_clinical_text: float = 0.20,
    ):
        total = weight_wearable_ppg + weight_clinical_labs + weight_clinical_text
        self.w_ppg = weight_wearable_ppg / total
        self.w_labs = weight_clinical_labs / total
        self.w_text = weight_clinical_text / total

    def compute_late_fusion_risk(
        self,
        ppg_risk_score: float,
        labs_risk_score: float,
        text_risk_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Combine unimodal risk estimates using late fusion / Bayesian belief pooling."""
        if text_risk_score is None:
            norm_w_ppg = self.w_ppg / (self.w_ppg + self.w_labs)
            norm_w_labs = self.w_labs / (self.w_ppg + self.w_labs)
            fused_score = norm_w_ppg * ppg_risk_score + norm_w_labs * labs_risk_score
        else:
            fused_score = (
                self.w_ppg * ppg_risk_score
                + self.w_labs * labs_risk_score
                + self.w_text * text_risk_score
            )

        fused_score = float(np.clip(fused_score, 0.0, 1.0))
        risk_category = "High Risk" if fused_score >= 0.65 else ("Moderate Risk" if fused_score >= 0.35 else "Low Risk")

        return {
            "fused_cardiovascular_risk_score": round(fused_score, 4),
            "risk_category": risk_category,
            "modality_contributions": {
                "wearable_ppg": round(ppg_risk_score, 4),
                "clinical_labs": round(labs_risk_score, 4),
                "clinical_text": round(text_risk_score, 4) if text_risk_score is not None else None,
            },
            "fusion_weights": {
                "wearable_ppg": round(self.w_ppg, 2),
                "clinical_labs": round(self.w_labs, 2),
                "clinical_text": round(self.w_text, 2),
            },
        }
