"""Unit tests for OpenCV/NumPy quality assessment and Python adaptive routing."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.hf_vit_detector import HuggingFaceViTDeepfakeDetector
from app.services.adaptive_engine import execute_adaptive_pipeline
from app.services.deepfake_model import run_image_deepfake_inference
from app.services.preprocessing import ExtractedFrame, PreprocessedImage, PreprocessedVideo
from app.services.quality_assessment import assess_image_quality, assess_video_quality


def _make_sharp_textured_image(width: int, height: int) -> np.ndarray:
    """Create a synthetic high-frequency crisp image with sharp geometric edges."""
    rng = np.random.default_rng(42)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Checkerboard (prime step 23 avoids artificial alignment with 8x8 DCT grid) + crisp edges
    step = 23
    for y in range(0, height, step):
        for x in range(0, width, step):
            if ((x // step) + (y // step)) % 2 == 0:
                img[y : y + step, x : x + step] = (210, 220, 235)
            else:
                img[y : y + step, x : x + step] = (35, 45, 70)
    cv2.circle(img, (width // 2, height // 2), min(width, height) // 4, (180, 120, 240), 4)
    cv2.rectangle(img, (width // 6, height // 6), (width // 2, height // 2), (40, 200, 160), 3)
    noise = rng.integers(0, 12, size=img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def _make_blurred_lowres_image(width: int = 240, height: int = 180) -> np.ndarray:
    base = _make_sharp_textured_image(width, height)
    return cv2.GaussianBlur(base, (21, 21), 8.0)


def _make_medium_image() -> np.ndarray:
    base = _make_sharp_textured_image(854, 480)
    return cv2.GaussianBlur(base, (5, 5), 1.4)


def test_quality_tiers_and_adaptive_routes_for_images() -> None:
    # 1. HIGH QUALITY image -> ROUTE_HQ_VISUAL_FREQUENCY
    hq_img = _make_sharp_textured_image(1280, 720)
    hq_pre = PreprocessedImage(hq_img, 1280, 720, file_size_bytes=450_000)
    hq_quality = assess_image_quality(hq_pre)
    assert hq_quality.quality_classification == "HIGH QUALITY"
    assert hq_quality.laplacian_variance >= 150.0
    hq_route, _ = execute_adaptive_pipeline(
        media_type="image",
        quality=hq_quality,
        preprocessed_image=hq_pre,
    )
    assert hq_route.route_id == "ROUTE_HQ_VISUAL_FREQUENCY"
    mod_ids = {m.module_id for m in hq_route.module_executions}
    assert "cnn_vit_visual_analysis" in mod_ids
    assert "frequency_domain_analysis" in mod_ids

    # 2. MEDIUM QUALITY image -> ROUTE_MQ_HYBRID_CONSISTENCY
    mq_img = _make_medium_image()
    mq_pre = PreprocessedImage(mq_img, 854, 480, file_size_bytes=95_000)
    mq_quality = assess_image_quality(mq_pre)
    assert mq_quality.quality_classification == "MEDIUM QUALITY"
    mq_route, _ = execute_adaptive_pipeline(
        media_type="image",
        quality=mq_quality,
        preprocessed_image=mq_pre,
    )
    assert mq_route.route_id == "ROUTE_MQ_HYBRID_CONSISTENCY"
    mq_ids = {m.module_id for m in mq_route.module_executions}
    assert "visual_analysis" in mq_ids
    assert "frame_consistency_analysis" in mq_ids
    assert "conditional_frequency_analysis" in mq_ids

    # 3. LOW QUALITY image -> ROUTE_LQ_TEMPORAL_BEHAVIORAL
    lq_img = _make_blurred_lowres_image(240, 180)
    lq_pre = PreprocessedImage(lq_img, 240, 180, file_size_bytes=6_500)
    lq_quality = assess_image_quality(lq_pre)
    assert lq_quality.quality_classification == "LOW QUALITY"
    lq_route, _ = execute_adaptive_pipeline(
        media_type="image",
        quality=lq_quality,
        preprocessed_image=lq_pre,
    )
    assert lq_route.route_id == "ROUTE_LQ_TEMPORAL_BEHAVIORAL"
    lq_ids = {m.module_id for m in lq_route.module_executions}
    assert "motion_temporal_analysis" in lq_ids
    assert "audio_analysis" in lq_ids


def test_low_quality_video_routes_to_motion_behavioral_and_audio_check() -> None:
    frames = []
    for idx in range(5):
        img = _make_blurred_lowres_image(240, 180)
        # Shift a bright marker to create real optical flow across frames
        cv2.circle(img, (40 + idx * 25, 90), 18, (230, 230, 230), -1)
        frames.append(ExtractedFrame(frame_index=idx * 5, timestamp_seconds=idx * 0.2, image_bgr=img))

    vid_pre = PreprocessedVideo(
        frames=frames,
        width=240,
        height=180,
        fps=25.0,
        total_frames=25,
        duration_seconds=1.0,
        file_size_bytes=28_000,
        has_audio_track=True,
    )
    quality = assess_video_quality(vid_pre)
    assert quality.quality_classification == "LOW QUALITY"
    assert quality.temporal_indicators is not None
    assert quality.temporal_indicators.sampled_frames == 5

    route, det = execute_adaptive_pipeline(
        media_type="video",
        quality=quality,
        preprocessed_video=vid_pre,
    )
    assert route.route_id == "ROUTE_LQ_TEMPORAL_BEHAVIORAL"
    status_by_id = {m.module_id: m.status for m in route.module_executions}
    assert status_by_id["motion_temporal_analysis"] == "EXECUTED"
    assert status_by_id["behavioral_analysis"] == "EXECUTED"
    assert status_by_id["audio_analysis"] == "NOT_AVAILABLE"
    if det.inference_available:
        assert det.frames_evaluated == 5
        assert det.prediction in ("REAL", "DEEPFAKE", "INCONCLUSIVE")
    else:
        assert det.prediction == "MODEL NOT CONFIGURED"
        assert det.confidence is None


def test_model_not_configured_never_generates_fake_predictions() -> None:
    disabled_detector = HuggingFaceViTDeepfakeDetector(enabled=False)
    assert not disabled_detector.is_ready()
    img = _make_sharp_textured_image(640, 480)
    out = run_image_deepfake_inference(img, "MEDIUM QUALITY", detector=disabled_detector)
    assert out.inference_available is False
    assert out.prediction == "MODEL NOT CONFIGURED"
    assert out.confidence is None
    assert out.probabilities == {}
    assert out.model_info.status == "MODEL_NOT_CONFIGURED"
