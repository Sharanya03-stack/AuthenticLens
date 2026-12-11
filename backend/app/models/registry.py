"""Centralized thread-safe multi-model registry for AuthenticLens."""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, List

from app.config import (
    DEEPFAKE_AUDIO_MODEL_ENABLED,
    DEEPFAKE_AUDIO_MODEL_ID,
    DEEPFAKE_MODEL_ENABLED,
    DEEPFAKE_MODEL_ID,
    DEEPFAKE_MODEL_LOCAL_ONLY,
    DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY,
    DEEPFAKE_SECONDARY_MODEL_ENABLED,
    DEEPFAKE_SECONDARY_MODEL_ID,
)
from app.models.hf_audio_detector import HuggingFaceAudioDeepfakeDetector
from app.models.hf_vit_detector import HuggingFaceViTDeepfakeDetector
from app.schemas import ModelInfo

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Singleton holder for cached visual and audio pretrained detectors."""

    def __init__(self) -> None:
        self._warmup_lock = threading.Lock()
        self._warmed_up = False
        self.primary_visual = HuggingFaceViTDeepfakeDetector(
            model_id=DEEPFAKE_MODEL_ID,
            local_files_only=DEEPFAKE_MODEL_LOCAL_ONLY,
            enabled=DEEPFAKE_MODEL_ENABLED,
            model_key="primary_visual_vit",
        )
        self.secondary_visual = HuggingFaceViTDeepfakeDetector(
            model_id=DEEPFAKE_SECONDARY_MODEL_ID,
            local_files_only=DEEPFAKE_MODEL_LOCAL_ONLY or DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY,
            enabled=DEEPFAKE_SECONDARY_MODEL_ENABLED,
            model_key="secondary_visual_swin",
        )
        self.audio_detector = HuggingFaceAudioDeepfakeDetector(
            model_id=DEEPFAKE_AUDIO_MODEL_ID,
            local_files_only=DEEPFAKE_MODEL_LOCAL_ONLY or DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY,
            enabled=DEEPFAKE_AUDIO_MODEL_ENABLED,
        )

    def warmup(self, include_optional: bool = True) -> Dict[str, bool]:
        """Idempotently preload configured models once during application startup."""
        with self._warmup_lock:
            if self._warmed_up:
                return {
                    "primary_visual": self.primary_visual.is_ready(),
                    "secondary_visual": self.secondary_visual.is_ready(),
                    "audio_detector": self.audio_detector.is_ready(),
                }
            t0 = time.perf_counter()
            primary_ok = self.primary_visual.ensure_loaded()
            sec_ok = self.secondary_visual.ensure_loaded() if include_optional else False
            aud_ok = self.audio_detector.ensure_loaded() if include_optional else False
            self._warmed_up = True
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Model registry warm-up completed in %.1f ms (primary=%s, secondary=%s, audio=%s)",
                elapsed_ms,
                primary_ok,
                sec_ok,
                aud_ok,
            )
            return {
                "primary_visual": primary_ok,
                "secondary_visual": sec_ok,
                "audio_detector": aud_ok,
            }

    def get_visual_detectors(self) -> List[HuggingFaceViTDeepfakeDetector]:
        return [self.primary_visual, self.secondary_visual]

    def get_all_model_infos(self) -> List[ModelInfo]:
        return [
            self.primary_visual.get_model_info(),
            self.secondary_visual.get_model_info(),
            self.audio_detector.get_model_info(),
        ]


model_registry = ModelRegistry()
