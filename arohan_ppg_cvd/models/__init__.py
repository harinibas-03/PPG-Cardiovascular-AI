"""
Models Package
==============
Unsupervised K-Means clustering, supervised Random Forest, hybrid pipeline, and persistence.
"""

from .unsupervised import PPGUnsupervisedClusterer
from .supervised import PPGSupervisedClassifier
from .hybrid_pipeline import HybridPPGClassifier
from .persistence import save_model_bundle, load_model_bundle
from .multimodal_schema import (
    ClinicalLabBiomarkers,
    ECGModalityData,
    IMUModalityData,
    ModalityProvenance,
    MultimodalFusionCoordinator,
    MultimodalPatientRecord,
    PPGModalityData,
    ResearchInsightsModality,
    SleepModalityData,
    VitalsModalityData,
)
from .gated_fusion import (
    DEFAULT_MODALITY_PRIORS,
    GatedMultimodalFusionEngine,
    Stage3ResearchBridge,
    build_stage4_patient_record,
)

__all__ = [
    "PPGUnsupervisedClusterer",
    "PPGSupervisedClassifier",
    "HybridPPGClassifier",
    "save_model_bundle",
    "load_model_bundle",
    "ClinicalLabBiomarkers",
    "ECGModalityData",
    "IMUModalityData",
    "ModalityProvenance",
    "MultimodalFusionCoordinator",
    "MultimodalPatientRecord",
    "PPGModalityData",
    "ResearchInsightsModality",
    "SleepModalityData",
    "VitalsModalityData",
    "DEFAULT_MODALITY_PRIORS",
    "GatedMultimodalFusionEngine",
    "Stage3ResearchBridge",
    "build_stage4_patient_record",
]
