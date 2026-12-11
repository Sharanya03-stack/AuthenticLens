"""Actual media quality assessment using OpenCV and NumPy.

Evaluates spatial resolution, sharpness (Laplacian variance), normalized blur,
8x8 compression blockiness, high-frequency noise, dynamic range, and (for videos)
temporal consistency across sampled frames.

Important: Quality classification strictly characterizes signal fidelity for
adaptive pipeline routing and MUST NOT be interpreted as a measure of media
authenticity.
"""

from __future__ import annotations

import math
from typing import List, Literal, Tuple

import cv2
import numpy as np

from app.config import QUALITY_THRESHOLDS, QualityThresholds
from app.schemas import (
    CompressionIndicators,
    QualityAssessmentResult,
    QualityTier,
    TemporalQualityIndicators,
)
from app.services.preprocessing import PreprocessedImage, PreprocessedVideo


AUTHENTICITY_DISCLAIMER = (
    "Quality assessment measures signal fidelity (resolution, sharpness, compression, "
    "and temporal stability) to select the optimal analysis route. Low resolution or "
    "compression does NOT imply that media is manipulated or inauthentic."
)


def _resolution_label(width: int, height: int) -> str:
    short_side = min(width, height)
    if short_side >= 2160:
        return f"{width}x{height} (4K UHD)"
    if short_side >= 1080:
        return f"{width}x{height} (Full HD)"
    if short_side >= 720:
        return f"{width}x{height} (HD 720p)"
    if short_side >= 480:
        return f"{width}x{height} (SD 480p)"
    if short_side >= 360:
        return f"{width}x{height} (Low-SD 360p)"
    return f"{width}x{height} (Low Resolution)"


def compute_laplacian_variance(gray: np.ndarray) -> float:
    """Measure image sharpness using variance of the 2D Laplacian operator."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def compute_blur_score(laplacian_var: float, gray: np.ndarray) -> Tuple[float, Literal["SHARP", "MODERATELY BLURRED", "HEAVILY BLURRED"]]:
    """Compute a normalized blur score in [0, 100] (0 = crisp, 100 = heavily blurred).

    Combines log-scaled Laplacian variance with Sobel edge energy so smooth
    backgrounds do not skew blur scores excessively.
    """
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.hypot(gx, gy)))

    # Map laplacian_var ~ [5 .. 600+] and edge_energy ~ [2 .. 60+] to sharpness [0 .. 100]
    lap_norm = min(1.0, math.log1p(max(0.0, laplacian_var)) / math.log1p(550.0))
    edge_norm = min(1.0, math.log1p(max(0.0, edge_energy)) / math.log1p(55.0))
    sharpness_0_100 = (0.72 * lap_norm + 0.28 * edge_norm) * 100.0
    blur_score = round(max(0.0, min(100.0, 100.0 - sharpness_0_100)), 2)

    if laplacian_var >= QUALITY_THRESHOLDS.high_min_laplacian_var and blur_score < 38.0:
        level: Literal["SHARP", "MODERATELY BLURRED", "HEAVILY BLURRED"] = "SHARP"
    elif laplacian_var >= QUALITY_THRESHOLDS.medium_min_laplacian_var and blur_score < 64.0:
        level = "MODERATELY BLURRED"
    else:
        level = "HEAVILY BLURRED"
    return blur_score, level


def compute_blockiness_score(gray: np.ndarray) -> float:
    """Estimate 8x8 JPEG/H.264 macroblock boundary artifacts in [0, 1].

    Compares absolute pixel differences across 8-pixel grid boundaries against
    interior pixel differences. Clean images have boundary/interior ratio ~1.0;
    heavily compressed JPEG/H.264 media exhibit elevated boundary discontinuities.
    """
    arr = gray.astype(np.float64)
    h, w = arr.shape
    if h < 24 or w < 24:
        return 0.0

    # Horizontal differences along columns
    dh = np.abs(arr[:, 1:] - arr[:, :-1])
    h_idx = np.arange(dh.shape[1])
    h_boundary = dh[:, (h_idx + 1) % 8 == 0]
    h_interior = dh[:, (h_idx + 1) % 8 != 0]

    # Vertical differences along rows
    dv = np.abs(arr[1:, :] - arr[:-1, :])
    v_idx = np.arange(dv.shape[0])
    v_boundary = dv[(v_idx + 1) % 8 == 0, :]
    v_interior = dv[(v_idx + 1) % 8 != 0, :]

    b_mean = 0.5 * (float(h_boundary.mean()) + float(v_boundary.mean()))
    i_mean = 0.5 * (float(h_interior.mean()) + float(v_interior.mean()))

    if i_mean < 1e-4:
        return 0.0
    excess_ratio = max(0.0, (b_mean / i_mean) - 1.0)
    # Normalize typical excess ratio [0.0 .. 0.65] into [0.0 .. 1.0]
    return round(min(1.0, excess_ratio / 0.65), 4)


def compute_noise_level(gray: np.ndarray) -> float:
    """Fast noise sigma estimator (Immerkaer 1996 3x3 Laplacian mask)."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    convolved = cv2.filter2D(gray.astype(np.float64), -1, kernel)
    h, w = gray.shape
    sigma = float(np.sum(np.abs(convolved))) * math.sqrt(0.5 * math.pi) / (6.0 * max(1, (w - 2) * (h - 2)))
    return round(sigma, 3)


def compute_compression_and_exposure(
    image_bgr: np.ndarray,
    file_size_bytes: int | None = None,
) -> CompressionIndicators:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    blockiness = compute_blockiness_score(gray)
    noise = compute_noise_level(gray)
    brightness_mean = round(float(np.mean(gray)), 2)
    contrast_std = round(float(np.std(gray)), 2)

    p5, p95 = np.percentile(gray, [5, 95])
    dynamic_range_score = round(min(100.0, max(0.0, float(p95 - p5) / 2.2)), 2)

    bpp: float | None = None
    if file_size_bytes is not None and w * h > 0:
        bpp = round((file_size_bytes * 8.0) / float(w * h), 3)

    if blockiness >= 0.35 or (bpp is not None and bpp < 0.35):
        severity: Literal["LOW", "MODERATE", "HIGH"] = "HIGH"
    elif blockiness >= 0.16 or (bpp is not None and bpp < 0.9):
        severity = "MODERATE"
    else:
        severity = "LOW"

    return CompressionIndicators(
        blockiness_score=blockiness,
        noise_level=noise,
        bits_per_pixel=bpp,
        brightness_mean=brightness_mean,
        contrast_std=contrast_std,
        dynamic_range_score=dynamic_range_score,
        compression_severity=severity,
    )


def _score_and_classify(
    *,
    width: int,
    height: int,
    laplacian_var: float,
    blur_score: float,
    compression: CompressionIndicators,
    temporal_score: float | None = None,
    thresholds: QualityThresholds = QUALITY_THRESHOLDS,
) -> Tuple[float, QualityTier, str]:
    pixels = width * height
    short_side = min(width, height)

    # 1. Resolution subscore [0..100]
    if pixels >= thresholds.high_min_pixels and short_side >= thresholds.high_min_short_side:
        res_score = 90.0 + min(10.0, (pixels / (1920 * 1080)) * 10.0)
    elif pixels >= thresholds.medium_min_pixels and short_side >= thresholds.medium_min_short_side:
        ratio = (pixels - thresholds.medium_min_pixels) / max(
            1, thresholds.high_min_pixels - thresholds.medium_min_pixels
        )
        res_score = 52.0 + ratio * 33.0
    else:
        ratio = min(1.0, pixels / max(1, thresholds.medium_min_pixels))
        res_score = 15.0 + ratio * 33.0

    # 2. Sharpness subscore [0..100]
    sharpness_score = max(0.0, 100.0 - blur_score)

    # 3. Signal cleanliness subscore [0..100] (penalizes heavy blocking & extreme noise)
    block_penalty = compression.blockiness_score * 55.0
    noise_penalty = max(0.0, (compression.noise_level - 10.0) * 1.8)
    cleanliness_score = max(10.0, min(100.0, 100.0 - block_penalty - noise_penalty))

    # 4. Exposure/contrast subscore [0..100]
    exposure_penalty = abs(compression.brightness_mean - 127.5) / 127.5 * 35.0
    exposure_score = max(
        20.0,
        min(100.0, 0.65 * compression.dynamic_range_score + 0.35 * (100.0 - exposure_penalty)),
    )

    if temporal_score is not None:
        composite = (
            0.30 * res_score
            + 0.30 * sharpness_score
            + 0.18 * cleanliness_score
            + 0.07 * exposure_score
            + 0.15 * temporal_score
        )
    else:
        composite = (
            0.36 * res_score
            + 0.34 * sharpness_score
            + 0.20 * cleanliness_score
            + 0.10 * exposure_score
        )

    composite = round(max(0.0, min(100.0, composite)), 2)

    reasons: List[str] = []

    # Tier determination combines composite score with explicit documented guardrails
    is_high_res = pixels >= thresholds.high_min_pixels and short_side >= thresholds.high_min_short_side
    is_med_res = pixels >= thresholds.medium_min_pixels and short_side >= thresholds.medium_min_short_side
    is_sharp = laplacian_var >= thresholds.high_min_laplacian_var
    is_acceptable_sharp = laplacian_var >= thresholds.medium_min_laplacian_var
    low_blocking = compression.blockiness_score <= thresholds.high_max_blockiness
    acceptable_blocking = compression.blockiness_score <= 0.55

    if composite >= thresholds.high_quality_min_score and is_high_res and is_sharp and low_blocking:
        tier: QualityTier = "HIGH QUALITY"
        reasons.append(
            f"Resolution ({width}x{height}), sharpness (Laplacian var {laplacian_var:.1f} >= "
            f"{thresholds.high_min_laplacian_var:.0f}), and low compression blocking "
            f"({compression.blockiness_score:.3f}) meet HIGH QUALITY criteria."
        )
    elif (
        composite >= thresholds.medium_quality_min_score
        and is_med_res
        and is_acceptable_sharp
        and acceptable_blocking
    ):
        tier = "MEDIUM QUALITY"
        factors = []
        if not is_high_res:
            factors.append(f"moderate resolution ({width}x{height})")
        if not is_sharp:
            factors.append(f"moderate sharpness (Laplacian var {laplacian_var:.1f})")
        if not low_blocking:
            factors.append(f"elevated compression blocking ({compression.blockiness_score:.3f})")
        if not factors:
            factors.append(f"composite quality score {composite:.1f}/100")
        reasons.append(
            f"Classified as MEDIUM QUALITY due to {', '.join(factors)}."
        )
    else:
        tier = "LOW QUALITY"
        factors = []
        if not is_med_res:
            factors.append(f"low resolution ({width}x{height})")
        if not is_acceptable_sharp:
            factors.append(f"severe blur / low sharpness (Laplacian var {laplacian_var:.1f})")
        if not acceptable_blocking or compression.compression_severity == "HIGH":
            factors.append(f"heavy compression artifacts (blockiness {compression.blockiness_score:.3f})")
        if not factors:
            factors.append(f"low composite signal score ({composite:.1f}/100)")
        reasons.append(
            f"Classified as LOW QUALITY due to {', '.join(factors)}."
        )

    return composite, tier, " ".join(reasons)


def assess_image_quality(
    media: PreprocessedImage,
    thresholds: QualityThresholds = QUALITY_THRESHOLDS,
) -> QualityAssessmentResult:
    """Run full OpenCV/NumPy quality assessment on an image."""
    gray = cv2.cvtColor(media.image_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = round(compute_laplacian_variance(gray), 2)
    blur_score, blur_level = compute_blur_score(lap_var, gray)
    compression = compute_compression_and_exposure(media.image_bgr, media.file_size_bytes)

    composite, tier, rationale = _score_and_classify(
        width=media.width,
        height=media.height,
        laplacian_var=lap_var,
        blur_score=blur_score,
        compression=compression,
        temporal_score=None,
        thresholds=thresholds,
    )

    return QualityAssessmentResult(
        resolution_width=media.width,
        resolution_height=media.height,
        resolution_label=_resolution_label(media.width, media.height),
        megapixels=round((media.width * media.height) / 1_000_000.0, 3),
        file_size_bytes=media.file_size_bytes,
        laplacian_variance=lap_var,
        blur_score=blur_score,
        blur_level=blur_level,
        composite_quality_score=composite,
        quality_classification=tier,
        classification_rationale=rationale,
        authenticity_disclaimer=AUTHENTICITY_DISCLAIMER,
        compression_indicators=compression,
        temporal_indicators=None,
        thresholds_used=thresholds.to_dict(),
    )


def assess_video_quality(
    media: PreprocessedVideo,
    thresholds: QualityThresholds = QUALITY_THRESHOLDS,
) -> QualityAssessmentResult:
    """Run OpenCV/NumPy spatial + temporal quality assessment across video frames."""
    lap_vars: List[float] = []
    blur_scores: List[float] = []
    block_scores: List[float] = []
    noise_levels: List[float] = []
    brightness_means: List[float] = []
    contrast_stds: List[float] = []
    dynamic_ranges: List[float] = []
    grays: List[np.ndarray] = []

    for ef in media.frames:
        gray = cv2.cvtColor(ef.image_bgr, cv2.COLOR_BGR2GRAY)
        grays.append(gray)
        lv = compute_laplacian_variance(gray)
        bs, _ = compute_blur_score(lv, gray)
        comp = compute_compression_and_exposure(ef.image_bgr, file_size_bytes=None)
        lap_vars.append(lv)
        blur_scores.append(bs)
        block_scores.append(comp.blockiness_score)
        noise_levels.append(comp.noise_level)
        brightness_means.append(comp.brightness_mean)
        contrast_stds.append(comp.contrast_std)
        dynamic_ranges.append(comp.dynamic_range_score)

    mean_lap = round(float(np.mean(lap_vars)), 2)
    std_lap = round(float(np.std(lap_vars)), 2)
    mean_blur = round(float(np.mean(blur_scores)), 2)

    if mean_lap >= thresholds.high_min_laplacian_var and mean_blur < 38.0:
        blur_level: Literal["SHARP", "MODERATELY BLURRED", "HEAVILY BLURRED"] = "SHARP"
    elif mean_lap >= thresholds.medium_min_laplacian_var and mean_blur < 64.0:
        blur_level = "MODERATELY BLURRED"
    else:
        blur_level = "HEAVILY BLURRED"

    mean_block = round(float(np.mean(block_scores)), 4)
    mean_noise = round(float(np.mean(noise_levels)), 3)
    mean_bright = round(float(np.mean(brightness_means)), 2)
    mean_contrast = round(float(np.mean(contrast_stds)), 2)
    mean_dyn = round(float(np.mean(dynamic_ranges)), 2)

    # Estimate effective bits-per-pixel per frame for video bitrate context
    total_pixels_video = max(1, media.width * media.height * max(1, media.total_frames))
    effective_bpp = round((media.file_size_bytes * 8.0) / float(total_pixels_video), 4)

    if mean_block >= 0.35 or effective_bpp < 0.04:
        severity: Literal["LOW", "MODERATE", "HIGH"] = "HIGH"
    elif mean_block >= 0.16 or effective_bpp < 0.12:
        severity = "MODERATE"
    else:
        severity = "LOW"

    compression = CompressionIndicators(
        blockiness_score=mean_block,
        noise_level=mean_noise,
        bits_per_pixel=effective_bpp,
        brightness_mean=mean_bright,
        contrast_std=mean_contrast,
        dynamic_range_score=mean_dyn,
        compression_severity=severity,
    )

    # Temporal consistency indicators across sampled frames
    hist_corrs: List[float] = []
    frame_diffs: List[float] = []
    for i in range(1, len(grays)):
        prev_g, curr_g = grays[i - 1], grays[i]
        h1 = cv2.calcHist([prev_g], [0], None, [64], [0, 256])
        h2 = cv2.calcHist([curr_g], [0], None, [64], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        hist_corrs.append(max(0.0, min(1.0, (corr + 1.0) / 2.0)))
        diff = float(np.mean(np.abs(curr_g.astype(np.float32) - prev_g.astype(np.float32))))
        frame_diffs.append(diff)

    temporal_consistency = (
        round(float(np.mean(hist_corrs)) * 100.0, 2) if hist_corrs else 100.0
    )
    mean_motion = round(float(np.mean(frame_diffs)), 2) if frame_diffs else 0.0
    bright_std = float(np.std(brightness_means)) if len(brightness_means) > 1 else 0.0
    exposure_stability = round(max(0.0, min(100.0, 100.0 - bright_std * 2.0)), 2)

    temporal_indicators = TemporalQualityIndicators(
        sampled_frames=len(media.frames),
        mean_sharpness=mean_lap,
        sharpness_std=std_lap,
        temporal_consistency_score=temporal_consistency,
        mean_motion_magnitude=mean_motion,
        exposure_stability_score=exposure_stability,
        fps=media.fps,
        duration_seconds=media.duration_seconds,
        has_audio_track=media.has_audio_track,
    )

    composite, tier, rationale = _score_and_classify(
        width=media.width,
        height=media.height,
        laplacian_var=mean_lap,
        blur_score=mean_blur,
        compression=compression,
        temporal_score=temporal_consistency,
        thresholds=thresholds,
    )

    return QualityAssessmentResult(
        resolution_width=media.width,
        resolution_height=media.height,
        resolution_label=_resolution_label(media.width, media.height),
        megapixels=round((media.width * media.height) / 1_000_000.0, 3),
        file_size_bytes=media.file_size_bytes,
        laplacian_variance=mean_lap,
        blur_score=mean_blur,
        blur_level=blur_level,
        composite_quality_score=composite,
        quality_classification=tier,
        classification_rationale=rationale,
        authenticity_disclaimer=AUTHENTICITY_DISCLAIMER,
        compression_indicators=compression,
        temporal_indicators=temporal_indicators,
        thresholds_used=thresholds.to_dict(),
    )
