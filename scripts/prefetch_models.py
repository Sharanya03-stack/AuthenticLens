"""Pre-download and verify AegisQ Forensics pretrained Hugging Face models into local cache."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    DEEPFAKE_AUDIO_MODEL_ID,
    DEEPFAKE_MODEL_ID,
    DEEPFAKE_SECONDARY_MODEL_ID,
)
from app.models.hf_audio_detector import HuggingFaceAudioDeepfakeDetector
from app.models.hf_vit_detector import HuggingFaceViTDeepfakeDetector


def main() -> None:
    print("Prefetching AegisQ Forensics pretrained models...")
    models = [
        ("Primary Visual (ViT)", HuggingFaceViTDeepfakeDetector(DEEPFAKE_MODEL_ID, local_files_only=False, enabled=True)),
        ("Secondary Visual (Swin)", HuggingFaceViTDeepfakeDetector(DEEPFAKE_SECONDARY_MODEL_ID, local_files_only=False, enabled=True)),
        ("Audio Voice Detector (Wav2Vec2)", HuggingFaceAudioDeepfakeDetector(DEEPFAKE_AUDIO_MODEL_ID, local_files_only=False, enabled=True)),
    ]
    for label, det in models:
        print(f"\n-> {label}...")
        info = det.get_model_info()
        print(f"   Status: {info.status} | Arch: {info.architecture} | Labels: {info.labels}")
        print(f"   Message: {info.message}")


if __name__ == "__main__":
    main()
