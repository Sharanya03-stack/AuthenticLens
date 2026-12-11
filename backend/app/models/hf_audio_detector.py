"""Pretrained Hugging Face Wav2Vec2 audio deepfake detection adapter.

Uses genuine fine-tuned audio classification weights (default:
garystafford/wav2vec2-deepfake-voice-detector) to detect synthetic/cloned speech
from 16 kHz mono waveforms. Returns None / MODEL_NOT_CONFIGURED cleanly if weights
are unavailable; never fabricates scores.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from app.config import (
    DEEPFAKE_AUDIO_MODEL_ENABLED,
    DEEPFAKE_AUDIO_MODEL_ID,
    DEEPFAKE_MODEL_LOCAL_ONLY,
)
from app.schemas import ModelInfo

try:
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    AutoFeatureExtractor = None  # type: ignore[assignment]
    AutoModelForAudioClassification = None  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class RawAudioPrediction:
    label: str  # "REAL" | "DEEPFAKE"
    confidence: float
    real_probability: float
    fake_probability: float
    raw_label_scores: Dict[str, float]


def _canonicalize_audio_label(raw_label: str) -> Optional[str]:
    low = raw_label.strip().lower()
    if any(tok in low for tok in ("fake", "spoof", "deepfake", "synthetic", "ai", "cloned")):
        return "DEEPFAKE"
    if any(tok in low for tok in ("real", "bonafide", "authentic", "human", "genuine")):
        return "REAL"
    return None


class HuggingFaceAudioDeepfakeDetector:
    """Thread-safe PyTorch adapter for Hugging Face audio classifiers."""

    def __init__(
        self,
        model_id: str = DEEPFAKE_AUDIO_MODEL_ID,
        local_files_only: bool = DEEPFAKE_MODEL_LOCAL_ONLY,
        enabled: bool = DEEPFAKE_AUDIO_MODEL_ENABLED,
    ) -> None:
        self._model_id = model_id
        self._local_files_only = local_files_only
        self._enabled = enabled
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._lock = threading.Lock()
        self._load_attempted = False
        self._load_time_ms: Optional[float] = None
        self._extractor = None
        self._model = None
        self._status: str = "MODEL_NOT_CONFIGURED"
        self._architecture: str = "AutoModelForAudioClassification (unloaded)"
        self._labels: List[str] = []
        self._fake_indices: List[int] = []
        self._real_indices: List[int] = []
        self._message: str = "Audio deepfake model has not been initialized yet."

    @property
    def load_time_ms(self) -> Optional[float]:
        return self._load_time_ms

    def ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self._status == "READY"

        with self._lock:
            if self._load_attempted:
                return self._status == "READY"

            t0 = time.perf_counter()
            try:
                if not self._enabled:
                    self._status = "MODEL_NOT_CONFIGURED"
                    self._message = (
                        "Audio deepfake model is disabled via DEEPFAKE_AUDIO_MODEL_ENABLED=false."
                    )
                    return False

                if not _TRANSFORMERS_AVAILABLE or AutoFeatureExtractor is None or AutoModelForAudioClassification is None:
                    self._status = "MODEL_NOT_CONFIGURED"
                    self._message = "Hugging Face 'transformers' library is not installed."
                    return False

                logger.info("Loading pretrained audio deepfake model: %s", self._model_id)
                try:
                    extractor = AutoFeatureExtractor.from_pretrained(
                        self._model_id,
                        local_files_only=True,
                    )
                    model = AutoModelForAudioClassification.from_pretrained(
                        self._model_id,
                        local_files_only=True,
                        low_cpu_mem_usage=True,
                    )
                except Exception:
                    if self._local_files_only:
                        raise
                    extractor = AutoFeatureExtractor.from_pretrained(
                        self._model_id,
                        local_files_only=False,
                    )
                    model = AutoModelForAudioClassification.from_pretrained(
                        self._model_id,
                        local_files_only=False,
                        low_cpu_mem_usage=True,
                    )
                model.to(self._device)
                model.eval()
                for param in model.parameters():
                    param.requires_grad_(False)

                id2label = getattr(model.config, "id2label", None) or {}
                labels = [str(id2label[idx]) for idx in sorted(id2label.keys())]
                fake_indices: List[int] = []
                real_indices: List[int] = []
                for idx in sorted(id2label.keys()):
                    canon = _canonicalize_audio_label(str(id2label[idx]))
                    if canon == "DEEPFAKE":
                        fake_indices.append(int(idx))
                    elif canon == "REAL":
                        real_indices.append(int(idx))

                if not fake_indices or not real_indices:
                    raise ValueError(
                        f"Audio model '{self._model_id}' labels {labels} do not map to REAL/DEEPFAKE."
                    )

                self._extractor = extractor
                self._model = model
                self._architecture = model.__class__.__name__
                self._labels = labels
                self._fake_indices = fake_indices
                self._real_indices = real_indices
                self._status = "READY"
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._message = (
                    f"Pretrained audio weights loaded from '{self._model_id}' ({self._architecture}) on {self._device.upper()}."
                )
                logger.info("%s (loaded in %.1f ms)", self._message, self._load_time_ms)
                return True
            except Exception as exc:
                self._extractor = None
                self._model = None
                self._status = "MODEL_NOT_CONFIGURED"
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._message = (
                    f"Pretrained audio weights for '{self._model_id}' could not be loaded "
                    f"({type(exc).__name__}: {exc})."
                )
                logger.warning(self._message)
                return False
            finally:
                self._load_attempted = True

    def is_ready(self) -> bool:
        return self.ensure_loaded()

    def get_model_info(self) -> ModelInfo:
        if not self._load_attempted:
            self.ensure_loaded()
        return ModelInfo(
            status=self._status,  # type: ignore[arg-type]
            model_id=self._model_id,
            architecture=self._architecture,
            framework=f"PyTorch {torch.__version__} + Hugging Face Transformers",
            device=self._device.upper(),
            modality="AUDIO",
            labels=self._labels,
            message=self._message,
        )

    def predict_waveform(
        self,
        waveform_16k: np.ndarray,
        sampling_rate: int = 16000,
    ) -> Optional[RawAudioPrediction]:
        """Run genuine Wav2Vec2 inference on a mono float32 waveform (capped to 12s for CPU responsiveness)."""
        if not self.ensure_loaded() or self._model is None or self._extractor is None:
            return None
        if waveform_16k.size < sampling_rate // 4:
            return None

        max_samples = sampling_rate * 12
        clip = waveform_16k[:max_samples].astype(np.float32)

        inputs = self._extractor(
            clip,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().tolist()

        id2label = getattr(self._model.config, "id2label", {})
        raw_scores: Dict[str, float] = {}
        real_prob = 0.0
        fake_prob = 0.0
        for idx, p in enumerate(probs):
            lbl = str(id2label.get(idx, idx))
            raw_scores[lbl] = round(float(p), 6)
            if idx in self._real_indices:
                real_prob += float(p)
            elif idx in self._fake_indices:
                fake_prob += float(p)

        total = real_prob + fake_prob
        if total > 0:
            real_prob /= total
            fake_prob /= total

        if fake_prob >= real_prob:
            pred_label = "DEEPFAKE"
            conf = fake_prob
        else:
            pred_label = "REAL"
            conf = real_prob

        return RawAudioPrediction(
            label=pred_label,
            confidence=round(float(conf), 4),
            real_probability=round(float(real_prob), 4),
            fake_probability=round(float(fake_prob), 4),
            raw_label_scores=raw_scores,
        )
