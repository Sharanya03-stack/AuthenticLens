"""Pretrained Hugging Face visual deepfake detection adapter (ViT, Swin, ConvNeXt, etc.).

Supports genuine fine-tuned weights from Hugging Face Hub, instant local-cache-first
loading, canonical binary REAL/DEEPFAKE label mapping, batched CPU inference, and
thread-safe PyTorch gradient saliency maps with frozen model parameters.
Never falls back to random weights.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import (
    DEEPFAKE_MODEL_ENABLED,
    DEEPFAKE_MODEL_ID,
    DEEPFAKE_MODEL_LOCAL_ONLY,
)
from app.models.base_detector import BaseDeepfakeDetector, RawImagePrediction
from app.schemas import ModelInfo

try:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    AutoImageProcessor = None  # type: ignore[assignment]
    AutoModelForImageClassification = None  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


def _canonicalize_label(raw_label: str) -> Optional[str]:
    low = raw_label.strip().lower()
    if any(
        tok in low
        for tok in ("fake", "deepfake", "manipulated", "synthetic", "artificial", "ai", "spoof", "generated")
    ):
        return "DEEPFAKE"
    if any(
        tok in low
        for tok in ("real", "realism", "authentic", "genuine", "human", "original", "natural")
    ):
        return "REAL"
    return None


class HuggingFaceViTDeepfakeDetector(BaseDeepfakeDetector):
    """Thread-safe PyTorch adapter for Hugging Face image classifiers."""

    def __init__(
        self,
        model_id: str = DEEPFAKE_MODEL_ID,
        local_files_only: bool = DEEPFAKE_MODEL_LOCAL_ONLY,
        enabled: bool = DEEPFAKE_MODEL_ENABLED,
        model_key: str = "primary_visual",
    ) -> None:
        self._model_key = model_key
        self._model_id = model_id
        self._local_files_only = local_files_only
        self._enabled = enabled
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._lock = threading.Lock()
        self._load_attempted = False
        self._load_time_ms: Optional[float] = None
        self._processor = None
        self._model = None
        self._status: str = "MODEL_NOT_CONFIGURED"
        self._architecture: str = "AutoModelForImageClassification (unloaded)"
        self._labels: List[str] = []
        self._fake_indices: List[int] = []
        self._real_indices: List[int] = []
        self._message: str = "Model has not been initialized yet."

    @property
    def model_key(self) -> str:
        return self._model_key

    @property
    def load_time_ms(self) -> Optional[float]:
        return self._load_time_ms

    def ensure_loaded(self) -> bool:
        """Load pretrained weights exactly once with safe double-checked locking."""
        if self._load_attempted:
            return self._status == "READY"

        with self._lock:
            if self._load_attempted:
                return self._status == "READY"

            t0 = time.perf_counter()
            try:
                if not self._enabled:
                    self._status = "MODEL_NOT_CONFIGURED"
                    self._message = f"Model '{self._model_id}' is disabled via configuration."
                    return False

                if not _TRANSFORMERS_AVAILABLE or AutoImageProcessor is None or AutoModelForImageClassification is None:
                    self._status = "MODEL_NOT_CONFIGURED"
                    self._message = (
                        "Hugging Face 'transformers' library is not installed. "
                        "Install transformers and safetensors to enable pretrained inference."
                    )
                    return False

                logger.info("Loading pretrained visual model (%s): %s", self._model_key, self._model_id)
                try:
                    processor = AutoImageProcessor.from_pretrained(
                        self._model_id,
                        local_files_only=True,
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        self._model_id,
                        local_files_only=True,
                        low_cpu_mem_usage=True,
                    )
                except Exception:
                    if self._local_files_only:
                        raise
                    processor = AutoImageProcessor.from_pretrained(
                        self._model_id,
                        local_files_only=False,
                    )
                    model = AutoModelForImageClassification.from_pretrained(
                        self._model_id,
                        local_files_only=False,
                        low_cpu_mem_usage=True,
                    )
                model.to(self._device)
                model.eval()
                # Freeze parameters so saliency backprop only computes input pixel gradients
                # (identical attribution, faster execution, and no per-weight grad memory overhead).
                for param in model.parameters():
                    param.requires_grad_(False)

                id2label = getattr(model.config, "id2label", None) or {}
                labels = [str(id2label[idx]) for idx in sorted(id2label.keys())]

                fake_indices: List[int] = []
                real_indices: List[int] = []
                for idx in sorted(id2label.keys()):
                    canon = _canonicalize_label(str(id2label[idx]))
                    if canon == "DEEPFAKE":
                        fake_indices.append(int(idx))
                    elif canon == "REAL":
                        real_indices.append(int(idx))

                if not fake_indices or not real_indices:
                    raise ValueError(
                        f"Model '{self._model_id}' labels {labels} do not expose both REAL and DEEPFAKE classes."
                    )

                self._processor = processor
                self._model = model
                self._architecture = model.__class__.__name__
                self._labels = labels
                self._fake_indices = fake_indices
                self._real_indices = real_indices
                self._status = "READY"
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._message = (
                    f"Pretrained weights loaded from '{self._model_id}' ({self._architecture}) on {self._device.upper()}."
                )
                logger.info("%s (loaded in %.1f ms)", self._message, self._load_time_ms)
                return True
            except Exception as exc:
                self._processor = None
                self._model = None
                self._status = "MODEL_NOT_CONFIGURED"
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._message = (
                    f"Pretrained weights for '{self._model_id}' could not be loaded "
                    f"({type(exc).__name__}: {exc}). Displaying MODEL NOT CONFIGURED."
                )
                logger.warning(self._message)
                return False
            finally:
                # Publish readiness ONLY after all fields are completely finalized inside lock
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
            modality="VISUAL",
            labels=self._labels,
            message=self._message,
        )

    def _probs_row_to_prediction(self, probs: List[float]) -> RawImagePrediction:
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

        return RawImagePrediction(
            label=pred_label,
            confidence=round(float(conf), 4),
            real_probability=round(float(real_prob), 4),
            fake_probability=round(float(fake_prob), 4),
            raw_label_scores=raw_scores,
        )

    def predict_pil_images(self, images: List[Image.Image]) -> List[Optional[RawImagePrediction]]:
        """Run deterministic batched PyTorch inference over one or more PIL RGB images."""
        if not images:
            return []
        if not self.ensure_loaded() or self._model is None or self._processor is None:
            return [None for _ in images]

        rgb_images = [img.convert("RGB") for img in images]
        inputs = self._processor(images=rgb_images, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)
            probs_batch = torch.softmax(outputs.logits, dim=-1).detach().cpu().tolist()

        return [self._probs_row_to_prediction(row) for row in probs_batch]

    def predict_pil_image(self, image: Image.Image) -> Optional[RawImagePrediction]:
        results = self.predict_pil_images([image])
        return results[0] if results else None

    def compute_saliency_map(self, image: Image.Image) -> Optional[np.ndarray]:
        """Compute genuine PyTorch gradient-based saliency map (Grad-Input magnitude) for DEEPFAKE logit.

        Because model parameters are frozen (requires_grad=False), only input pixel_values
        gradients are computed — preserving exact mathematical attribution, thread safety,
        and low memory footprint.
        """
        if not self.ensure_loaded() or self._model is None or self._processor is None:
            return None

        rgb_image = image.convert("RGB")
        inputs = self._processor(images=rgb_image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self._device).clone().detach().requires_grad_(True)

        with torch.enable_grad():
            outputs = self._model(pixel_values=pixel_values)
            target_logit = outputs.logits[0, self._fake_indices].sum()
            (grad,) = torch.autograd.grad(target_logit, pixel_values, retain_graph=False)

        if grad is None:
            return None

        attr = (grad * pixel_values).detach().abs().mean(dim=1)[0].cpu().numpy()
        attr = cv2.GaussianBlur(attr.astype(np.float32), (9, 9), 2.5)

        p_low, p_high = float(np.percentile(attr, 5)), float(np.percentile(attr, 99))
        if p_high - p_low < 1e-8:
            return np.zeros_like(attr, dtype=np.float32)
        norm = np.clip((attr - p_low) / (p_high - p_low), 0.0, 1.0)
        return norm.astype(np.float32)
