"""Abstract model adapter interface for deepfake detection backends.

Designed for extensibility so additional CNN, frequency, temporal, or audio
anti-spoofing models can be registered in future development phases without
changing route or service contracts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

from PIL import Image

from app.schemas import ModelInfo


@dataclass
class RawImagePrediction:
    label: str  # "REAL" | "DEEPFAKE"
    confidence: float
    real_probability: float
    fake_probability: float
    raw_label_scores: Dict[str, float]


class BaseDeepfakeDetector(ABC):
    """Base interface implemented by all genuine pretrained deepfake detectors."""

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        """Return model metadata and load readiness state."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True strictly when verified pretrained weights are loaded."""

    @abstractmethod
    def predict_pil_image(self, image: Image.Image) -> Optional[RawImagePrediction]:
        """Run genuine neural inference on a PIL RGB image, or return None if unconfigured."""
