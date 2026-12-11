"""Application configuration, model registry settings, security limits, and quality thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Set


BASE_DIR = Path(__file__).resolve().parent.parent
TMP_UPLOAD_DIR = BASE_DIR / "tmp_uploads"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "analyses.db"
EVAL_RESULTS_DIR = DATA_DIR / "evaluations"
DATASETS_DIR = BASE_DIR.parent / "datasets"
YUNET_MODEL_PATH = Path(__file__).resolve().parent / "models" / "weights" / "face_detection_yunet_2023mar.onnx"

# Ensure working directories exist on startup (never exposed via API)
TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --- Security & Upload Limits ---
MAX_IMAGE_SIZE_BYTES: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "15")) * 1024 * 1024
MAX_VIDEO_SIZE_BYTES: int = int(os.getenv("MAX_VIDEO_SIZE_MB", "50")) * 1024 * 1024
UPLOAD_TTL_SECONDS: int = int(os.getenv("UPLOAD_TTL_SECONDS", "1800"))
API_RATE_LIMIT_PER_MINUTE: int = int(os.getenv("AEGISQ_RATE_LIMIT_PER_MIN", "120"))
OPTIONAL_API_KEY: str = os.getenv("AEGISQ_API_KEY", "").strip()
CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv(
        "AEGISQ_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if o.strip()
]

ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_EXTENSIONS: Set[str] = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS


# --- Deepfake Model Registry Configuration ---
# Primary Visual Model: Vision Transformer fine-tuned for real vs deepfake detection
DEEPFAKE_MODEL_ID: str = os.getenv(
    "DEEPFAKE_MODEL_ID",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
)
# Secondary Visual Model: Distinct Swin Transformer architecture for cross-model comparison
DEEPFAKE_SECONDARY_MODEL_ID: str = os.getenv(
    "DEEPFAKE_SECONDARY_MODEL_ID",
    "Organika/sdxl-detector",
)
# Audio Deepfake Model: Wav2Vec2 fine-tuned for synthetic/cloned voice detection
DEEPFAKE_AUDIO_MODEL_ID: str = os.getenv(
    "DEEPFAKE_AUDIO_MODEL_ID",
    "garystafford/wav2vec2-deepfake-voice-detector",
)

DEEPFAKE_MODEL_LOCAL_ONLY: bool = (
    os.getenv("DEEPFAKE_MODEL_LOCAL_ONLY", "false").lower() == "true"
)
# Optional secondary/audio models load instantaneously from local cache by default so live
# API requests never stall on large downloads; run scripts/prefetch_models.py or set
# DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY=false to download them automatically.
DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY: bool = (
    os.getenv("DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY", "true").lower() == "true"
)
DEEPFAKE_MODEL_ENABLED: bool = (
    os.getenv("DEEPFAKE_MODEL_ENABLED", "true").lower() == "true"
)
DEEPFAKE_SECONDARY_MODEL_ENABLED: bool = (
    os.getenv("DEEPFAKE_SECONDARY_MODEL_ENABLED", "true").lower() == "true"
)
DEEPFAKE_AUDIO_MODEL_ENABLED: bool = (
    os.getenv("DEEPFAKE_AUDIO_MODEL_ENABLED", "true").lower() == "true"
)

# Default multi-model fusion strategy: "quality_weighted" | "reliability_calibrated" | "conservative_consensus"
DEFAULT_FUSION_STRATEGY: str = os.getenv("AEGISQ_FUSION_STRATEGY", "quality_weighted")
# Warm up primary pretrained model during FastAPI startup lifespan so initial requests stay fast
WARMUP_ON_STARTUP: bool = os.getenv("AEGISQ_WARMUP_ON_STARTUP", "true").lower() == "true"


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable, documented thresholds for media quality classification.

    Note: Quality classification measures signal fidelity (resolution, sharpness,
    compression artifacts, temporal stability) purely to drive adaptive detection
    routing. Low media quality does NOT imply low authenticity.
    """

    # Resolution thresholds (total pixels = width * height)
    high_min_pixels: int = 1280 * 720        # >= 720p (~0.92 MP)
    high_min_short_side: int = 640
    medium_min_pixels: int = 640 * 360       # >= 360p (~0.23 MP)
    medium_min_short_side: int = 320

    # Sharpness thresholds via Laplacian variance (cv2.Laplacian(gray, CV_64F).var())
    high_min_laplacian_var: float = 150.0
    medium_min_laplacian_var: float = 45.0

    # Compression / 8x8 blockiness artifact threshold (higher = stronger JPEG/codec blocks)
    high_max_blockiness: float = 0.22
    frequency_analysis_max_blockiness: float = 0.35

    # Composite quality score cutoffs (0-100 scale)
    high_quality_min_score: float = 70.0
    medium_quality_min_score: float = 42.0

    # Video frame sampling settings
    video_max_sampled_frames: int = 10
    video_min_sampled_frames: int = 3

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


QUALITY_THRESHOLDS = QualityThresholds()
