"""Multi-model deepfake inference service for images and videos.

Coordinates genuine pretrained visual detectors (primary ViT + optional secondary Swin)
and optional audio deepfake outputs, feeding them into the quality-aware Fusion Engine.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from app.models.base_detector import BaseDeepfakeDetector
from app.models.hf_vit_detector import HuggingFaceViTDeepfakeDetector
from app.models.registry import model_registry
from app.schemas import (
    DeepfakeModelOutput,
    FusionStrategy,
    IndividualModelPrediction,
    ModelInfo,
    QualityAssessmentResult,
    QualityTier,
    SuspiciousFinding,
)
from app.services.fusion_engine import fuse_model_predictions
from app.services.preprocessing import ExtractedFrame
from app.utils.media_utils import (
    detect_faces_bgr,
    draw_bbox_on_copy,
    encode_bgr_thumbnail_data_url,
)


def get_detector() -> HuggingFaceViTDeepfakeDetector:
    """Return the primary visual detector (preserved for Phase 1 compatibility)."""
    return model_registry.primary_visual


def _predict_batch(
    detector: BaseDeepfakeDetector,
    images: List[Image.Image],
) -> List[Any]:
    """Use batched inference when supported by the detector adapter, else fall back cleanly."""
    if not images:
        return []
    batch_fn = getattr(detector, "predict_pil_images", None)
    if callable(batch_fn):
        return list(batch_fn(images))
    return [detector.predict_pil_image(img) for img in images]


def _bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _reliability_note(quality_tier: QualityTier, inference_available: bool, prediction: str) -> str:
    if not inference_available:
        return (
            "Deepfake prediction is unavailable because pretrained model weights are not configured. "
            "Quality metrics and signal telemetry above are NOT authenticity predictions."
        )
    if prediction == "INCONCLUSIVE":
        return (
            "Result marked INCONCLUSIVE because combined model evidence fell within the uncertainty "
            "band or models disagreed under degraded signal conditions. Manual forensic review recommended."
        )
    if quality_tier == "HIGH QUALITY":
        return (
            "High signal fidelity allows full multi-model visual, facial, and frequency inspection. "
            "Model predictions are decision-support indicators, not definitive forensic proof."
        )
    if quality_tier == "MEDIUM QUALITY":
        return (
            "Moderate compression or blur may attenuate fine visual artifacts; "
            "fusion confidence has been calibrated alongside consistency telemetry."
        )
    return (
        "LOW QUALITY input: visual classifier reliability is significantly reduced on heavily "
        "compressed, blurred, or low-resolution media. Prioritize temporal/behavioral/audio cues."
    )


def _audio_dict_to_individual_pred(audio_data: Optional[Dict[str, Any]]) -> Optional[IndividualModelPrediction]:
    if not audio_data or not audio_data.get("has_audio_track"):
        return None
    if audio_data.get("is_silent"):
        return IndividualModelPrediction(
            model_key="audio_wav2vec2",
            model_id=model_registry.audio_detector.get_model_info().model_id,
            architecture=model_registry.audio_detector.get_model_info().architecture,
            modality="AUDIO",
            status="SKIPPED",
            note="Audio track is silent; skipped neural voice inference.",
        )
    npd = audio_data.get("neural_prediction")
    if npd:
        return IndividualModelPrediction(
            model_key="audio_wav2vec2",
            model_id=npd["model_id"],
            architecture=npd["architecture"],
            modality="AUDIO",
            status="EXECUTED",
            prediction=npd["prediction"],
            confidence=npd["confidence"],
            real_probability=npd["real_probability"],
            fake_probability=npd["fake_probability"],
            frames_evaluated=1,
            note=f"Evaluated {audio_data.get('duration_seconds', 0)}s 16 kHz speech waveform.",
        )
    info = model_registry.audio_detector.get_model_info()
    return IndividualModelPrediction(
        model_key="audio_wav2vec2",
        model_id=info.model_id,
        architecture=info.architecture,
        modality="AUDIO",
        status="MODEL_NOT_CONFIGURED" if info.status != "READY" else "SKIPPED",
        note=info.message,
    )


def run_image_deepfake_inference(
    image_bgr: np.ndarray,
    quality_tier: QualityTier,
    detector: BaseDeepfakeDetector | None = None,
    *,
    quality: QualityAssessmentResult | None = None,
    enable_secondary: bool = True,
    fusion_strategy: Optional[FusionStrategy] = None,
) -> DeepfakeModelOutput:
    """Run primary (+ optional secondary) pretrained visual inference and quality-aware fusion."""
    primary = detector or get_detector()
    primary_info: ModelInfo = primary.get_model_info()
    pil_full = _bgr_to_pil(image_bgr)

    individual_models: List[IndividualModelPrediction] = []
    suspicious_findings: List[SuspiciousFinding] = []
    frame_predictions: List[Dict[str, Any]] = []

    # 1. Primary visual detector
    primary_pred = primary.predict_pil_image(pil_full) if primary.is_ready() else None
    if primary_pred is not None:
        individual_models.append(
            IndividualModelPrediction(
                model_key=getattr(primary, "model_key", "primary_visual_vit"),
                model_id=primary_info.model_id,
                architecture=primary_info.architecture,
                modality="VISUAL",
                status="EXECUTED",
                prediction=primary_pred.label,  # type: ignore[arg-type]
                confidence=primary_pred.confidence,
                real_probability=primary_pred.real_probability,
                fake_probability=primary_pred.fake_probability,
                frames_evaluated=1,
                note="Full-image pretrained visual classification.",
            )
        )
        frame_predictions.append(
            {
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "prediction": primary_pred.label,
                "real_probability": primary_pred.real_probability,
                "fake_probability": primary_pred.fake_probability,
            }
        )
    else:
        individual_models.append(
            IndividualModelPrediction(
                model_key=getattr(primary, "model_key", "primary_visual_vit"),
                model_id=primary_info.model_id,
                architecture=primary_info.architecture,
                modality="VISUAL",
                status="MODEL_NOT_CONFIGURED",
                note=primary_info.message,
            )
        )

    # 2. Secondary distinct visual architecture (Swin Transformer) when using default registry
    if detector is None and enable_secondary:
        sec = model_registry.secondary_visual
        sec_info = sec.get_model_info()
        sec_pred = sec.predict_pil_image(pil_full) if sec.is_ready() else None
        if sec_pred is not None:
            individual_models.append(
                IndividualModelPrediction(
                    model_key=sec.model_key,
                    model_id=sec_info.model_id,
                    architecture=sec_info.architecture,
                    modality="VISUAL",
                    status="EXECUTED",
                    prediction=sec_pred.label,  # type: ignore[arg-type]
                    confidence=sec_pred.confidence,
                    real_probability=sec_pred.real_probability,
                    fake_probability=sec_pred.fake_probability,
                    frames_evaluated=1,
                    note="Secondary Swin Transformer cross-architecture verification.",
                )
            )
        else:
            individual_models.append(
                IndividualModelPrediction(
                    model_key=sec.model_key,
                    model_id=sec_info.model_id,
                    architecture=sec_info.architecture,
                    modality="VISUAL",
                    status="MODEL_NOT_CONFIGURED",
                    note=sec_info.message,
                )
            )

    # 3. Suspicious region inspection via primary detector (face ROI + 2x2 quadrants)
    if primary_pred is not None:
        h, w = image_bgr.shape[:2]
        faces = detect_faces_bgr(image_bgr)
        if faces:
            fx, fy, fw, fh = faces[0]
            pad_x, pad_y = int(fw * 0.2), int(fh * 0.2)
            x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
            x1, y1 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
            face_crop = image_bgr[y0:y1, x0:x1]
            if face_crop.size > 0:
                face_pred = primary.predict_pil_image(_bgr_to_pil(face_crop))
                if face_pred is not None:
                    annotated = draw_bbox_on_copy(
                        image_bgr,
                        (x0, y0, x1 - x0, y1 - y0),
                        color=(92, 92, 246) if face_pred.fake_probability >= 0.5 else (160, 215, 80),
                        label=f"Face ROI ({face_pred.fake_probability * 100:.1f}% fake)",
                    )
                    suspicious_findings.append(
                        SuspiciousFinding(
                            finding_type="REGION",
                            label="Detected Face Region (ROI)",
                            bbox=[x0, y0, x1 - x0, y1 - y0],
                            fake_probability=face_pred.fake_probability,
                            real_probability=face_pred.real_probability,
                            note=(
                                f"Neural classifier evaluated cropped face region: "
                                f"{face_pred.label} ({face_pred.confidence * 100:.1f}% confidence)."
                            ),
                            thumbnail_data_url=encode_bgr_thumbnail_data_url(annotated, max_width=320),
                        )
                    )

        if w >= 256 and h >= 256:
            mid_x, mid_y = w // 2, h // 2
            quadrants = [
                ("Top-Left Quadrant", (0, 0, mid_x, mid_y)),
                ("Top-Right Quadrant", (mid_x, 0, w - mid_x, mid_y)),
                ("Bottom-Left Quadrant", (0, mid_y, mid_x, h - mid_y)),
                ("Bottom-Right Quadrant", (mid_x, mid_y, w - mid_x, h - mid_y)),
            ]
            quad_crops = [
                _bgr_to_pil(image_bgr[qy : qy + qh, qx : qx + qw])
                for _, (qx, qy, qw, qh) in quadrants
            ]
            quad_preds = _predict_batch(primary, quad_crops)
            quad_results = []
            for (q_name, bbox), q_pred in zip(quadrants, quad_preds):
                if q_pred is not None:
                    quad_results.append((q_name, bbox, q_pred))

            quad_results.sort(key=lambda item: item[2].fake_probability, reverse=True)
            if quad_results:
                top_name, top_bbox, top_pred = quad_results[0]
                if top_pred.fake_probability >= 0.45 or not suspicious_findings:
                    annotated = draw_bbox_on_copy(
                        image_bgr,
                        top_bbox,
                        color=(139, 92, 246),
                        label=f"{top_name} ({top_pred.fake_probability * 100:.1f}%)",
                    )
                    suspicious_findings.append(
                        SuspiciousFinding(
                            finding_type="REGION",
                            label=f"Highest-Anomaly Region: {top_name}",
                            bbox=list(top_bbox),
                            fake_probability=top_pred.fake_probability,
                            real_probability=top_pred.real_probability,
                            note=(
                                f"Highest regional synthetic probability across 2x2 spatial scan: "
                                f"{top_pred.fake_probability * 100:.1f}% DEEPFAKE."
                            ),
                            thumbnail_data_url=encode_bgr_thumbnail_data_url(annotated, max_width=320),
                        )
                    )

    executed_count = sum(1 for m in individual_models if m.status == "EXECUTED")
    if executed_count == 0:
        return DeepfakeModelOutput(
            inference_available=False,
            prediction="MODEL NOT CONFIGURED",
            confidence=None,
            probabilities={},
            aggregation_method=None,
            frames_evaluated=0,
            frame_predictions=[],
            suspicious_findings=[],
            model_info=primary.get_model_info(),
            individual_models=individual_models,
            fusion=None,
            reliability_note=_reliability_note(quality_tier, False, "MODEL NOT CONFIGURED"),
        )

    if quality is not None:
        fusion = fuse_model_predictions(
            models=individual_models,
            quality=quality,
            strategy=fusion_strategy,
        )
        final_pred = fusion.final_prediction
        final_conf = fusion.fused_confidence
        final_probs = fusion.fused_probabilities
        agg_desc = (
            f"Multi-model '{fusion.strategy}' fusion across {fusion.models_contributing} visual model(s)"
        )
    else:
        fusion = None
        ref = next(m for m in individual_models if m.status == "EXECUTED")
        final_pred = ref.prediction or "UNAVAILABLE"
        final_conf = ref.confidence
        final_probs = {
            "REAL": ref.real_probability or 0.0,
            "DEEPFAKE": ref.fake_probability or 0.0,
        }
        agg_desc = "Single-frame full-image ViT softmax classification"

    return DeepfakeModelOutput(
        inference_available=True,
        prediction=final_pred,  # type: ignore[arg-type]
        confidence=final_conf,
        probabilities=final_probs,
        aggregation_method=agg_desc,
        frames_evaluated=1,
        frame_predictions=frame_predictions,
        suspicious_findings=suspicious_findings,
        model_info=primary.get_model_info(),
        individual_models=individual_models,
        fusion=fusion,
        reliability_note=_reliability_note(quality_tier, True, final_pred),
    )


def run_video_deepfake_inference(
    frames: List[ExtractedFrame],
    quality_tier: QualityTier,
    detector: BaseDeepfakeDetector | None = None,
    *,
    quality: QualityAssessmentResult | None = None,
    audio_data: Optional[Dict[str, Any]] = None,
    enable_secondary: bool = True,
    fusion_strategy: Optional[FusionStrategy] = None,
) -> DeepfakeModelOutput:
    """Run frame-level visual inference (+ optional secondary & audio fusion) across video frames."""
    primary = detector or get_detector()
    primary_info: ModelInfo = primary.get_model_info()
    individual_models: List[IndividualModelPrediction] = []
    frame_preds: List[Dict[str, Any]] = []
    frame_pairs = []

    if primary.is_ready():
        # Batch frame inference in chunks of 4 for fast, bounded-memory CPU execution
        chunk_size = 4
        for start in range(0, len(frames), chunk_size):
            chunk = frames[start : start + chunk_size]
            pil_chunk = [_bgr_to_pil(ef.image_bgr) for ef in chunk]
            preds = _predict_batch(primary, pil_chunk)
            for ef, pred in zip(chunk, preds):
                if pred is None:
                    continue
                entry = {
                    "frame_index": ef.frame_index,
                    "timestamp_seconds": ef.timestamp_seconds,
                    "prediction": pred.label,
                    "confidence": pred.confidence,
                    "real_probability": pred.real_probability,
                    "fake_probability": pred.fake_probability,
                }
                frame_preds.append(entry)
                frame_pairs.append((ef, pred))

        if frame_preds:
            fake_arr = np.array([fp["fake_probability"] for fp in frame_preds], dtype=np.float64)
            mean_fake = float(np.mean(fake_arr))
            k = min(3, len(fake_arr))
            top_k_fake = float(np.mean(np.sort(fake_arr)[-k:]))
            agg_fake = 0.7 * mean_fake + 0.3 * top_k_fake
            agg_real = max(0.0, 1.0 - agg_fake)
            p_label = "DEEPFAKE" if agg_fake >= 0.5 else "REAL"
            individual_models.append(
                IndividualModelPrediction(
                    model_key=getattr(primary, "model_key", "primary_visual_vit"),
                    model_id=primary_info.model_id,
                    architecture=primary_info.architecture,
                    modality="VISUAL",
                    status="EXECUTED",
                    prediction=p_label,  # type: ignore[arg-type]
                    confidence=round(max(agg_fake, agg_real), 4),
                    real_probability=round(agg_real, 4),
                    fake_probability=round(agg_fake, 4),
                    frames_evaluated=len(frame_preds),
                    note=f"70% mean ({mean_fake:.3f}) + 30% top-{k} peak ({top_k_fake:.3f}) across {len(frame_preds)} frames.",
                )
            )
    else:
        individual_models.append(
            IndividualModelPrediction(
                model_key=getattr(primary, "model_key", "primary_visual_vit"),
                model_id=primary_info.model_id,
                architecture=primary_info.architecture,
                modality="VISUAL",
                status="MODEL_NOT_CONFIGURED",
                note=primary_info.message,
            )
        )

    # Secondary Swin model on 3 key frames (start, middle, end) for fast cross-architecture check
    if detector is None and enable_secondary and frames:
        sec = model_registry.secondary_visual
        sec_info = sec.get_model_info()
        if sec.is_ready():
            key_indices = sorted(set([0, len(frames) // 2, len(frames) - 1]))
            sec_fakes = []
            for ki in key_indices:
                sp = sec.predict_pil_image(_bgr_to_pil(frames[ki].image_bgr))
                if sp is not None:
                    sec_fakes.append(sp.fake_probability)
            if sec_fakes:
                sf = float(np.mean(sec_fakes))
                sr = max(0.0, 1.0 - sf)
                individual_models.append(
                    IndividualModelPrediction(
                        model_key=sec.model_key,
                        model_id=sec_info.model_id,
                        architecture=sec_info.architecture,
                        modality="VISUAL",
                        status="EXECUTED",
                        prediction="DEEPFAKE" if sf >= 0.5 else "REAL",
                        confidence=round(max(sf, sr), 4),
                        real_probability=round(sr, 4),
                        fake_probability=round(sf, 4),
                        frames_evaluated=len(sec_fakes),
                        note=f"Cross-architecture Swin check across {len(sec_fakes)} key frames.",
                    )
                )
        else:
            individual_models.append(
                IndividualModelPrediction(
                    model_key=sec.model_key,
                    model_id=sec_info.model_id,
                    architecture=sec_info.architecture,
                    modality="VISUAL",
                    status="MODEL_NOT_CONFIGURED",
                    note=sec_info.message,
                )
            )

    # Audio model contribution (when audio track was extracted and evaluated)
    aud_pred = _audio_dict_to_individual_pred(audio_data)
    if aud_pred is not None:
        individual_models.append(aud_pred)

    executed_count = sum(1 for m in individual_models if m.status == "EXECUTED")
    if executed_count == 0:
        return DeepfakeModelOutput(
            inference_available=False,
            prediction="MODEL NOT CONFIGURED",
            confidence=None,
            probabilities={},
            aggregation_method=None,
            frames_evaluated=0,
            frame_predictions=[],
            suspicious_findings=[],
            model_info=primary.get_model_info(),
            individual_models=individual_models,
            fusion=None,
            reliability_note=_reliability_note(quality_tier, False, "MODEL NOT CONFIGURED"),
        )

    # Top-3 suspicious frames
    frame_pairs.sort(key=lambda item: item[1].fake_probability, reverse=True)
    suspicious_findings: List[SuspiciousFinding] = []
    for ef, pred in frame_pairs[:3]:
        suspicious_findings.append(
            SuspiciousFinding(
                finding_type="FRAME",
                label=f"Frame #{ef.frame_index} ({ef.timestamp_seconds:.2f}s)",
                frame_index=ef.frame_index,
                timestamp_seconds=ef.timestamp_seconds,
                fake_probability=pred.fake_probability,
                real_probability=pred.real_probability,
                note=(
                    f"Frame-level neural score: {pred.fake_probability * 100:.1f}% DEEPFAKE / "
                    f"{pred.real_probability * 100:.1f}% REAL."
                ),
                thumbnail_data_url=encode_bgr_thumbnail_data_url(ef.image_bgr, max_width=300),
            )
        )

    if quality is not None:
        fusion = fuse_model_predictions(
            models=individual_models,
            quality=quality,
            strategy=fusion_strategy,
        )
        final_pred = fusion.final_prediction
        final_conf = fusion.fused_confidence
        final_probs = fusion.fused_probabilities
        agg_desc = (
            f"Multi-model '{fusion.strategy}' fusion across {fusion.models_contributing} model(s) "
            f"({len(frame_preds)} video frames evaluated)"
        )
    else:
        fusion = None
        ref = next(m for m in individual_models if m.status == "EXECUTED")
        final_pred = ref.prediction or "UNAVAILABLE"
        final_conf = ref.confidence
        final_probs = {
            "REAL": ref.real_probability or 0.0,
            "DEEPFAKE": ref.fake_probability or 0.0,
        }
        agg_desc = f"Frame-level ViT aggregation across {len(frame_preds)} uniformly sampled frames"

    return DeepfakeModelOutput(
        inference_available=True,
        prediction=final_pred,  # type: ignore[arg-type]
        confidence=final_conf,
        probabilities=final_probs,
        aggregation_method=agg_desc,
        frames_evaluated=len(frame_preds),
        frame_predictions=frame_preds,
        suspicious_findings=suspicious_findings,
        model_info=primary.get_model_info(),
        individual_models=individual_models,
        fusion=fusion,
        reliability_note=_reliability_note(quality_tier, True, final_pred),
    )
