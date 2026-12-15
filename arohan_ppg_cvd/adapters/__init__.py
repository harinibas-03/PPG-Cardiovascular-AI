"""
Adapters module for external PPG and multimodal wearable datasets.
"""

from .spandan_adapter import SpandanAdapter
from .upload_parser import parse_and_validate_upload, UploadValidationError
from .ppg_dalia_adapter import PPGDaliaAdapter
from .ptt_adapter import PulseTransitTimeAdapter
from .auricle_adapter import AuricleAdapter
from .lifesnaps_adapter import LifeSnapsAdapter

__all__ = [
    "SpandanAdapter",
    "parse_and_validate_upload",
    "UploadValidationError",
    "PPGDaliaAdapter",
    "PulseTransitTimeAdapter",
    "AuricleAdapter",
    "LifeSnapsAdapter",
]
