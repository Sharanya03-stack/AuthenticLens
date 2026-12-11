"""Advanced Quality-Aware Adaptive Decision Engine (Phase 3).

Inspects input quality, available media modalities (visual, temporal, facial, audio),
selects and executes independent detection modules, monitors reliability and failure
states gracefully, invokes multi-model result fusion, and packages Explainable AI artifacts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import QUALITY_THRESHOLDS
from app.models.registry import model_registry
from app.schemas import (
    AdaptiveModuleExecution,
    AdaptiveRoutingDecision,
    DeepfakeModelOutput,
    ForensicArtifacts,
    FusionStrategy,
    MediaType,
    QualityAssessmentResult,
)
from app.services.audio_analysis import run_audio_forensic_analysis
from app.services.deepfake_model import (
    run_image_deepfake_inference,
    run_video_deepfake_inference,
)
from app.services.explainability import build_forensic_artifacts
from app.services.facial_analysis import analyze_image_face, analyze_video_faces
from app.services.image_analysis import (
    run_frequency_domain_analysis,
    run_spatial_patch_consistency,
)
from app.services.preprocessing import PreprocessedImage, PreprocessedVideo
from app.services.video_analysis import (
    run_behavioral_face_tracking_analysis,
    run_frame_consistency_analysis,
    run_motion_temporal_analysis,
)

logger = logging.getLogger(__name__)


def _merge_temporal_timelines(
    frame_timeline: List[Dict[str, Any]],
    flow_timeline: List[Dict[str, Any]],
    frame_preds: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_idx: Dict[int, Dict[str, Any]] = {}
    for row in frame_timeline:
        idx = int(row["frame_index"])
        by_idx[idx] = dict(row)
    for row in flow_timeline:
        idx = int(row["frame_index"])
        by_idx.setdefault(idx, {"frame_index": idx, "timestamp_seconds": row["timestamp_seconds"]})
        by_idx[idx]["optical_flow_magnitude"] = row.get("optical_flow_magnitude", 0.0)
    for row in frame_preds:
        idx = int(row["frame_index"])
        by_idx.setdefault(idx, {"frame_index": idx, "timestamp_seconds": row["timestamp_seconds"]})
        by_idx[idx]["fake_probability_pct"] = round(float(row["fake_probability"]) * 100.0, 1)
    return [by_idx[k] for k in sorted(by_idx.keys())]


def execute_adaptive_pipeline(
    *,
    media_type: MediaType,
    quality: QualityAssessmentResult,
    preprocessed_image: PreprocessedImage | None = None,
    preprocessed_video: PreprocessedVideo | None = None,
    file_path: Path | None = None,
    fusion_strategy: Optional[FusionStrategy] = None,
    generate_xai: bool = True,
) -> Tuple[AdaptiveRoutingDecision, DeepfakeModelOutput]:
    """Backward-compatible wrapper returning (AdaptiveRoutingDecision, DeepfakeModelOutput)."""
    decision, detection, _ = execute_adaptive_pipeline_with_artifacts(
        media_type=media_type,
        quality=quality,
        preprocessed_image=preprocessed_image,
        preprocessed_video=preprocessed_video,
        file_path=file_path,
        fusion_strategy=fusion_strategy,
        generate_xai=generate_xai,
    )
    return decision, detection


def execute_adaptive_pipeline_with_artifacts(
    *,
    media_type: MediaType,
    quality: QualityAssessmentResult,
    preprocessed_image: PreprocessedImage | None = None,
    preprocessed_video: PreprocessedVideo | None = None,
    file_path: Path | None = None,
    fusion_strategy: Optional[FusionStrategy] = None,
    generate_xai: bool = True,
) -> Tuple[AdaptiveRoutingDecision, DeepfakeModelOutput, ForensicArtifacts]:
    """Select and execute independent detection modules dynamically based on media quality & modalities."""
    tier = quality.quality_classification
    executions: List[AdaptiveModuleExecution] = []
    activated_modules: List[str] = []
    has_limitations = False

    available_modalities: List[str] = ["VISUAL"]
    if media_type == "video":
        available_modalities.append("TEMPORAL")
        if preprocessed_video is not None and preprocessed_video.has_audio_track:
            available_modalities.append("AUDIO")

    rep_bgr = (
        preprocessed_image.image_bgr
        if preprocessed_image is not None
        else preprocessed_video.frames[len(preprocessed_video.frames) // 2].image_bgr  # type: ignore[union-attr]
    )

    frequency_data: Optional[Dict[str, Any]] = None
    facial_data: Optional[Dict[str, Any]] = None
    audio_data: Optional[Dict[str, Any]] = None
    frame_timeline: List[Dict[str, Any]] = []
    flow_timeline: List[Dict[str, Any]] = []

    # Helper to execute facial landmark/texture analysis safely
    def _run_facial_module(reason: str, reliability: float) -> None:
        nonlocal facial_data, has_limitations
        try:
            if media_type == "image" and preprocessed_image is not None:
                facial_data = analyze_image_face(preprocessed_image.image_bgr)
                has_face = facial_data.get("faces_detected", 0) > 0
            else:
                facial_data = analyze_video_faces(preprocessed_video.frames, preprocessed_video.fps)  # type: ignore[union-attr]
                has_face = facial_data.get("faces_detected_frames", 0) > 0

            if has_face and "FACIAL" not in available_modalities:
                available_modalities.append("FACIAL")

            activated_modules.append("Facial Landmark & Artifact Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="facial_artifact_analysis",
                    module_name="Facial Landmark & Artifact Analysis",
                    category="FACIAL",
                    status="EXECUTED",
                    selection_reason=reason,
                    summary=facial_data["summary"],
                    reliability_score=reliability if has_face else 0.35,
                    metrics={
                        "detector_backend": facial_data.get("detector_backend"),
                        "landmarks_available": facial_data.get("landmarks_available"),
                        "faces_count_or_frames": (
                            facial_data.get("faces_detected")
                            if media_type == "image"
                            else facial_data.get("faces_detected_frames")
                        ),
                        "texture_mismatch_flagged": (facial_data.get("texture_artifacts") or {}).get(
                            "texture_mismatch_flagged"
                        ),
                        "geometry_anomaly_flagged": (facial_data.get("geometry") or {}).get(
                            "geometry_anomaly_flagged"
                        ),
                    },
                )
            )
        except Exception as exc:
            logger.warning("Facial module failed: %s", exc)
            has_limitations = True
            executions.append(
                AdaptiveModuleExecution(
                    module_id="facial_artifact_analysis",
                    module_name="Facial Landmark & Artifact Analysis",
                    category="FACIAL",
                    status="FAILED",
                    selection_reason=reason,
                    summary=f"Facial module encountered an error ({type(exc).__name__}); pipeline continued safely.",
                    reliability_score=0.0,
                    metrics={},
                )
            )

    # Helper to run audio extraction + Wav2Vec2 + lip-sync for videos
    def _run_audio_module(reason: str) -> None:
        nonlocal audio_data, has_limitations
        if media_type != "video" or file_path is None:
            executions.append(
                AdaptiveModuleExecution(
                    module_id="audio_analysis",
                    module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                    category="AUDIO",
                    status="SKIPPED",
                    selection_reason="Audio analysis only activates on video containers with audio streams.",
                    summary="No audio stream in static image.",
                    reliability_score=0.0,
                    metrics={"audio_track_detected": False},
                )
            )
            return

        try:
            mouth_series = (facial_data or {}).get("mouth_motion_series") or []
            audio_data = run_audio_forensic_analysis(file_path, mouth_motion_series=mouth_series)
            if not audio_data.get("has_audio_track"):
                executions.append(
                    AdaptiveModuleExecution(
                        module_id="audio_analysis",
                        module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                        category="AUDIO",
                        status="SKIPPED",
                        selection_reason=reason,
                        summary=audio_data["summary"],
                        reliability_score=0.0,
                        metrics={"audio_track_detected": False},
                    )
                )
            elif audio_data.get("is_silent"):
                executions.append(
                    AdaptiveModuleExecution(
                        module_id="audio_analysis",
                        module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                        category="AUDIO",
                        status="SKIPPED",
                        selection_reason=reason,
                        summary=audio_data["summary"],
                        reliability_score=0.2,
                        metrics={
                            "audio_track_detected": True,
                            "is_silent": True,
                            "rms_db": audio_data.get("rms_db"),
                        },
                    )
                )
            else:
                if "AUDIO" not in available_modalities:
                    available_modalities.append("AUDIO")
                m_status = audio_data.get("model_status")
                if m_status == "EXECUTED":
                    activated_modules.append("Audio Spectrogram & Wav2Vec2 Voice Analysis")
                    status_out = "EXECUTED"
                    rel = 0.78
                else:
                    has_limitations = True
                    status_out = "NOT_AVAILABLE"
                    rel = 0.45
                npd = audio_data.get("neural_prediction") or {}
                lip = audio_data.get("lip_sync") or {}
                executions.append(
                    AdaptiveModuleExecution(
                        module_id="audio_analysis",
                        module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                        category="AUDIO",
                        status=status_out,  # type: ignore[arg-type]
                        selection_reason=reason,
                        summary=audio_data["summary"],
                        reliability_score=rel,
                        metrics={
                            "audio_track_detected": True,
                            "duration_seconds": audio_data.get("duration_seconds"),
                            "rms_db": audio_data.get("rms_db"),
                            "voice_prediction": npd.get("prediction"),
                            "voice_confidence": npd.get("confidence"),
                            "lip_sync_status": lip.get("status"),
                            "lip_sync_correlation": lip.get("correlation"),
                        },
                    )
                )
        except Exception as exc:
            logger.warning("Audio analysis failed: %s", exc)
            has_limitations = True
            executions.append(
                AdaptiveModuleExecution(
                    module_id="audio_analysis",
                    module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                    category="AUDIO",
                    status="FAILED",
                    selection_reason=reason,
                    summary=f"Audio module failed gracefully ({type(exc).__name__}).",
                    reliability_score=0.0,
                    metrics={},
                )
            )

    # =========================================================================
    # ROUTE 1: HIGH QUALITY -> Multi-Model Visual + 2D FFT Frequency + Facial Artifact Analysis
    # =========================================================================
    if tier == "HIGH QUALITY":
        route_id = "ROUTE_HQ_VISUAL_FREQUENCY"
        route_name = "High-Fidelity Visual + Frequency + Facial Pipeline"
        selection_reason = (
            f"Input achieved HIGH QUALITY (score {quality.composite_quality_score}/100, "
            f"{quality.resolution_width}x{quality.resolution_height}, Laplacian variance "
            f"{quality.laplacian_variance}). High spatial fidelity preserves fine textures, "
            f"high-frequency spectral signatures, and facial landmark boundaries."
        )

        # Facial landmark & texture module (runs before audio/video fusion so mouth motion is ready)
        _run_facial_module(
            "High resolution allows accurate YuNet 5-point landmark geometry and facial boundary texture inspection.",
            reliability=0.86,
        )

        # Optional audio inspection on HQ videos when audio track is present
        if media_type == "video" and preprocessed_video is not None and preprocessed_video.has_audio_track:
            _run_audio_module("Video contains an audio track; extracting spectrogram and running Wav2Vec2 voice verification.")

        # Visual multi-model neural inference + fusion
        if media_type == "image" and preprocessed_image is not None:
            detection_output = run_image_deepfake_inference(
                preprocessed_image.image_bgr,
                tier,
                quality=quality,
                fusion_strategy=fusion_strategy,
            )
        else:
            # Also collect lightweight frame consistency timeline for video investigation workspace
            fc = run_frame_consistency_analysis(preprocessed_video.frames)  # type: ignore[union-attr]
            frame_timeline = fc.get("timeline") or []
            detection_output = run_video_deepfake_inference(
                preprocessed_video.frames,  # type: ignore[union-attr]
                tier,
                quality=quality,
                audio_data=audio_data,
                fusion_strategy=fusion_strategy,
            )

        if detection_output.inference_available:
            activated_modules.append("Visual Deepfake Classifier Ensemble (ViT + Swin)")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="cnn_vit_visual_analysis",
                    module_name="Visual Deepfake Classifier Ensemble (ViT + Swin)",
                    category="VISUAL",
                    status="EXECUTED",
                    selection_reason="Primary multi-architecture visual detectors for sharp, high-resolution inputs.",
                    summary=(
                        f"Evaluated {detection_output.frames_evaluated} frame(s) across "
                        f"{detection_output.fusion.models_contributing if detection_output.fusion else 1} model(s); "
                        f"fused verdict: {detection_output.prediction} "
                        f"({(detection_output.confidence or 0.0) * 100:.1f}%)."
                    ),
                    reliability_score=0.88,
                    metrics={
                        "frames_evaluated": detection_output.frames_evaluated,
                        "prediction": detection_output.prediction,
                        "confidence": detection_output.confidence,
                        "models_executed": sum(
                            1 for m in detection_output.individual_models if m.status == "EXECUTED"
                        ),
                    },
                )
            )
        else:
            has_limitations = True
            executions.append(
                AdaptiveModuleExecution(
                    module_id="cnn_vit_visual_analysis",
                    module_name="Visual Deepfake Classifier Ensemble (ViT + Swin)",
                    category="VISUAL",
                    status="NOT_AVAILABLE",
                    selection_reason="Primary visual detector for high-resolution inputs.",
                    summary=detection_output.model_info.message,
                    reliability_score=0.0,
                    metrics={"model_status": detection_output.model_info.status},
                )
            )

        # 2D FFT Frequency-Domain Analysis
        frequency_data = run_frequency_domain_analysis(rep_bgr, include_visual_map=generate_xai)
        activated_modules.append("Frequency-Domain Spectral Analysis (2D FFT)")
        executions.append(
            AdaptiveModuleExecution(
                module_id="frequency_domain_analysis",
                module_name="Frequency-Domain Spectral Analysis (2D FFT)",
                category="FREQUENCY",
                status="EXECUTED",
                selection_reason=(
                    "Low compression blocking preserves high-frequency spectral signatures "
                    "useful for inspecting generative upsampling artifacts."
                ),
                summary=frequency_data["interpretation"],
                reliability_score=0.82,
                metrics={
                    k: v
                    for k, v in frequency_data.items()
                    if k not in ("radial_profile", "spectrum_data_url")
                },
            )
        )

    # =========================================================================
    # ROUTE 2: MEDIUM QUALITY -> Visual + Temporal/Spatial Consistency + Conditional Frequency + Facial
    # =========================================================================
    elif tier == "MEDIUM QUALITY":
        route_id = "ROUTE_MQ_HYBRID_CONSISTENCY"
        route_name = "Medium-Quality Hybrid Consistency Pipeline"
        selection_reason = (
            f"Input classified as MEDIUM QUALITY (score {quality.composite_quality_score}/100, "
            f"blur score {quality.blur_score}/100, compression severity "
            f"{quality.compression_indicators.compression_severity}). Combining calibrated visual "
            f"detection with {'temporal frame' if media_type == 'video' else 'spatial patch'} "
            f"consistency, facial checks, and blockiness-gated frequency analysis."
        )

        _run_facial_module(
            "Medium-quality media still supports coarse YuNet facial landmark and boundary inspection.",
            reliability=0.68,
        )

        if media_type == "video" and preprocessed_video is not None and preprocessed_video.has_audio_track:
            _run_audio_module("Audio track detected in medium-quality video; running spectrogram and Wav2Vec2 verification.")

        # Consistency module (video inter-frame + spatial patch)
        if media_type == "video" and preprocessed_video is not None:
            consistency_metrics = run_frame_consistency_analysis(preprocessed_video.frames)
            frame_timeline = consistency_metrics.get("timeline") or []
            activated_modules.append("Frame Consistency Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="frame_consistency_analysis",
                    module_name="Frame Consistency Analysis",
                    category="TEMPORAL",
                    status="EXECUTED",
                    selection_reason=(
                        "Medium-quality video benefits from cross-frame histogram and sharpness "
                        "stability analysis to compensate for spatial compression."
                    ),
                    summary=(
                        f"Consistency score {consistency_metrics['consistency_score']}/100 across "
                        f"{consistency_metrics['frame_pairs_evaluated']} frame transitions."
                    ),
                    reliability_score=0.76,
                    metrics={k: v for k, v in consistency_metrics.items() if k != "timeline"},
                )
            )
        else:
            patch_metrics = run_spatial_patch_consistency(rep_bgr)
            activated_modules.append("Spatial Patch Consistency Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="frame_consistency_analysis",
                    module_name="Spatial Patch Consistency Analysis",
                    category="VISUAL",
                    status="EXECUTED",
                    selection_reason=(
                        "Single-image medium-quality input evaluated across 3x3 spatial patches "
                        "for localized noise and sharpness uniformity."
                    ),
                    summary=(
                        f"Spatial consistency score {patch_metrics['spatial_consistency_score']}/100 "
                        f"across {patch_metrics['patches_evaluated']} patches."
                    ),
                    reliability_score=0.70,
                    metrics=patch_metrics,
                )
            )

        # Conditional Frequency Analysis gated by 8x8 blockiness
        blockiness = quality.compression_indicators.blockiness_score
        if blockiness <= QUALITY_THRESHOLDS.frequency_analysis_max_blockiness:
            frequency_data = run_frequency_domain_analysis(rep_bgr, include_visual_map=generate_xai)
            activated_modules.append("Conditional Frequency-Domain Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="conditional_frequency_analysis",
                    module_name="Conditional Frequency-Domain Analysis",
                    category="FREQUENCY",
                    status="EXECUTED",
                    selection_reason=(
                        f"Blockiness ({blockiness:.3f}) is below cutoff "
                        f"({QUALITY_THRESHOLDS.frequency_analysis_max_blockiness:.2f}), "
                        f"so spectral features remain partially informative."
                    ),
                    summary=frequency_data["interpretation"],
                    reliability_score=0.58,
                    metrics={
                        k: v
                        for k, v in frequency_data.items()
                        if k not in ("radial_profile", "spectrum_data_url")
                    },
                )
            )
        else:
            has_limitations = True
            executions.append(
                AdaptiveModuleExecution(
                    module_id="conditional_frequency_analysis",
                    module_name="Conditional Frequency-Domain Analysis",
                    category="FREQUENCY",
                    status="SKIPPED",
                    selection_reason=(
                        f"Skipped because 8x8 compression blockiness ({blockiness:.3f}) exceeds "
                        f"threshold ({QUALITY_THRESHOLDS.frequency_analysis_max_blockiness:.2f}), "
                        f"which masks high-frequency generative spectra."
                    ),
                    summary="Frequency analysis skipped to avoid false spectral conclusions from heavy compression.",
                    reliability_score=0.0,
                    metrics={"blockiness_score": blockiness},
                )
            )

        # Visual multi-model inference + fusion
        if media_type == "image" and preprocessed_image is not None:
            detection_output = run_image_deepfake_inference(
                preprocessed_image.image_bgr,
                tier,
                quality=quality,
                fusion_strategy=fusion_strategy,
            )
        else:
            detection_output = run_video_deepfake_inference(
                preprocessed_video.frames,  # type: ignore[union-attr]
                tier,
                quality=quality,
                audio_data=audio_data,
                fusion_strategy=fusion_strategy,
            )

        if detection_output.inference_available:
            activated_modules.append("Visual Deepfake Classifier Ensemble (Calibrated)")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="visual_analysis",
                    module_name="Visual Deepfake Classifier Ensemble (Calibrated)",
                    category="VISUAL",
                    status="EXECUTED",
                    selection_reason="Provides calibrated multi-model visual inference under moderate degradation.",
                    summary=(
                        f"Evaluated {detection_output.frames_evaluated} frame(s); "
                        f"fused verdict: {detection_output.prediction} "
                        f"({(detection_output.confidence or 0.0) * 100:.1f}%)."
                    ),
                    reliability_score=0.68,
                    metrics={
                        "frames_evaluated": detection_output.frames_evaluated,
                        "prediction": detection_output.prediction,
                        "confidence": detection_output.confidence,
                    },
                )
            )
        else:
            has_limitations = True
            executions.append(
                AdaptiveModuleExecution(
                    module_id="visual_analysis",
                    module_name="Visual Deepfake Classifier Ensemble (Calibrated)",
                    category="VISUAL",
                    status="NOT_AVAILABLE",
                    selection_reason="Baseline visual classifier for medium-quality inputs.",
                    summary=detection_output.model_info.message,
                    reliability_score=0.0,
                    metrics={"model_status": detection_output.model_info.status},
                )
            )

    # =========================================================================
    # ROUTE 3: LOW QUALITY -> Optical Flow + Temporal/Behavioral + Facial Tracking + Audio + Dampened Visual
    # =========================================================================
    else:
        route_id = "ROUTE_LQ_TEMPORAL_BEHAVIORAL"
        route_name = "Low-Quality Temporal, Behavioral & Audio Resilience Pipeline"
        selection_reason = (
            f"Input classified as LOW QUALITY (score {quality.composite_quality_score}/100, "
            f"{quality.resolution_width}x{quality.resolution_height}, blur score {quality.blur_score}/100). "
            f"High-frequency pixel artifacts are heavily attenuated, so frequency analysis is bypassed "
            f"in favor of optical-flow temporal consistency, facial tracking, audio forensics, and "
            f"heavily reliability-dampened visual reference fusion."
        )
        has_limitations = True

        if media_type == "video" and preprocessed_video is not None:
            # 1. Optical flow & temporal motion
            motion_metrics = run_motion_temporal_analysis(preprocessed_video.frames)
            flow_timeline = motion_metrics.get("flow_timeline") or []
            fc = run_frame_consistency_analysis(preprocessed_video.frames)
            frame_timeline = fc.get("timeline") or []

            activated_modules.append("Motion & Optical-Flow Temporal Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="motion_temporal_analysis",
                    module_name="Motion & Optical-Flow Temporal Analysis",
                    category="TEMPORAL",
                    status="EXECUTED",
                    selection_reason=(
                        "Dense optical flow remains informative even when per-frame resolution or "
                        "sharpness is severely degraded."
                    ),
                    summary=(
                        f"Optical flow smoothness {motion_metrics['temporal_smoothness_score']}/100 "
                        f"(mean flow {motion_metrics['mean_optical_flow_magnitude']} px/step, "
                        f"jitter {motion_metrics['flow_acceleration_jitter']})."
                    ),
                    reliability_score=0.74,
                    metrics={
                        k: v
                        for k, v in motion_metrics.items()
                        if k not in ("flow_timeline", "anomalous_transitions")
                    },
                )
            )

            # 2. Facial landmark tracking (where detectable) + behavioral tracking
            _run_facial_module(
                "Checks whether YuNet facial landmarks can still be reliably tracked across low-quality frames.",
                reliability=0.45,
            )
            behav_metrics = run_behavioral_face_tracking_analysis(preprocessed_video.frames)
            activated_modules.append("Behavioral Face-Tracking Analysis")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="behavioral_analysis",
                    module_name="Behavioral Face-Tracking Analysis",
                    category="BEHAVIORAL",
                    status="EXECUTED",
                    selection_reason="Evaluates coarse facial pose trajectory and luminance stability.",
                    summary=behav_metrics["note"],
                    reliability_score=0.55 if behav_metrics.get("faces_detected_frames", 0) >= 2 else 0.25,
                    metrics=behav_metrics,
                )
            )

            # 3. Real Audio Extraction + Spectrogram + Wav2Vec2 + Lip-Sync
            if file_path is not None:
                _run_audio_module(
                    "Audio modality is unaffected by visual blur/compression and prioritized on LOW QUALITY video."
                )
            else:
                # In-memory unit test path without backing file_path
                if preprocessed_video.has_audio_track:
                    executions.append(
                        AdaptiveModuleExecution(
                            module_id="audio_analysis",
                            module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                            category="AUDIO",
                            status="NOT_AVAILABLE",
                            selection_reason="Audio track flagged on in-memory video without container file path.",
                            summary="Container file unavailable for ffmpeg audio extraction in in-memory mode.",
                            reliability_score=0.0,
                            metrics={"audio_track_detected": True},
                        )
                    )
                else:
                    executions.append(
                        AdaptiveModuleExecution(
                            module_id="audio_analysis",
                            module_name="Audio Spectrogram, Wav2Vec2 & Lip-Sync Analysis",
                            category="AUDIO",
                            status="SKIPPED",
                            selection_reason="Audio analysis only activates when an audio stream is present.",
                            summary="No audio track detected in uploaded video.",
                            reliability_score=0.0,
                            metrics={"audio_track_detected": False},
                        )
                    )

            detection_output = run_video_deepfake_inference(
                preprocessed_video.frames,
                tier,
                quality=quality,
                audio_data=audio_data,
                fusion_strategy=fusion_strategy,
            )
        else:
            patch_metrics = run_spatial_patch_consistency(rep_bgr)
            activated_modules.append("Coarse Spatial Consistency Fallback")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="motion_temporal_analysis",
                    module_name="Motion & Temporal Consistency Analysis",
                    category="TEMPORAL",
                    status="SKIPPED",
                    selection_reason="Primary module for LOW QUALITY video streams.",
                    summary=(
                        "Skipped for static single-frame image (no temporal axis). "
                        "Executed coarse spatial patch consistency fallback instead."
                    ),
                    reliability_score=0.45,
                    metrics={"reason": "static_image_no_temporal_axis", **patch_metrics},
                )
            )
            executions.append(
                AdaptiveModuleExecution(
                    module_id="behavioral_analysis",
                    module_name="Behavioral Face-Tracking Analysis",
                    category="BEHAVIORAL",
                    status="SKIPPED",
                    selection_reason="Requires multi-frame video sequence.",
                    summary="Not applicable to single-frame image uploads.",
                    reliability_score=0.0,
                    metrics={"reason": "static_image"},
                )
            )
            _run_audio_module("Audio analysis requires a video container with audio track.")
            detection_output = run_image_deepfake_inference(
                preprocessed_image.image_bgr,  # type: ignore[union-attr]
                tier,
                quality=quality,
                fusion_strategy=fusion_strategy,
            )

        if detection_output.inference_available:
            activated_modules.append("Visual Classifier (Low-Quality Dampened Reference)")
            executions.append(
                AdaptiveModuleExecution(
                    module_id="baseline_visual_reference",
                    module_name="Visual Classifier (Low-Quality Dampened Reference)",
                    category="VISUAL",
                    status="EXECUTED",
                    selection_reason=(
                        "Provides genuine pretrained neural reference with heavy temperature dampening "
                        "and explicit LOW QUALITY reliability warning."
                    ),
                    summary=(
                        f"Reference verdict: {detection_output.prediction} "
                        f"({(detection_output.confidence or 0.0) * 100:.1f}% fused score; "
                        f"visual weight attenuated for LOW QUALITY media)."
                    ),
                    reliability_score=0.38,
                    metrics={
                        "frames_evaluated": detection_output.frames_evaluated,
                        "prediction": detection_output.prediction,
                        "confidence": detection_output.confidence,
                        "low_quality_caveat": True,
                    },
                )
            )
        else:
            executions.append(
                AdaptiveModuleExecution(
                    module_id="baseline_visual_reference",
                    module_name="Visual Classifier (Low-Quality Dampened Reference)",
                    category="VISUAL",
                    status="NOT_AVAILABLE",
                    selection_reason="Baseline pretrained visual reference.",
                    summary=detection_output.model_info.message,
                    reliability_score=0.0,
                    metrics={"model_status": detection_output.model_info.status},
                )
            )

    decision = AdaptiveRoutingDecision(
        input_quality=tier,
        media_type=media_type,
        available_modalities=available_modalities,
        route_id=route_id,
        route_name=route_name,
        selection_reason=selection_reason,
        activated_modules=activated_modules,
        module_executions=executions,
        processing_status=(
            "COMPLETED_WITH_LIMITATIONS" if has_limitations else "COMPLETED"
        ),
    )

    merged_timeline = _merge_temporal_timelines(
        frame_timeline, flow_timeline, detection_output.frame_predictions
    )

    # Pick the most suspicious video frame (or input image) for gradient saliency overlay
    saliency_target_bgr = rep_bgr
    if media_type == "video" and preprocessed_video is not None and detection_output.suspicious_findings:
        top_idx = detection_output.suspicious_findings[0].frame_index
        for ef in preprocessed_video.frames:
            if ef.frame_index == top_idx:
                saliency_target_bgr = ef.image_bgr
                break

    if generate_xai:
        artifacts = build_forensic_artifacts(
            representative_bgr=saliency_target_bgr,
            primary_detector=model_registry.primary_visual,
            quality=quality,
            adaptive_decision=decision,
            detection_output=detection_output,
            frequency_data=frequency_data,
            facial_data=facial_data,
            temporal_timeline=merged_timeline,
            audio_data=audio_data,
        )
    else:
        artifacts = ForensicArtifacts()

    return decision, detection_output, artifacts
