"""Explainable AI (XAI) Visualization & Structured Forensic Evidence Generator (Phase 5).

Produces:
- Genuine PyTorch input-gradient saliency overlays (Grad-Input magnitude on target DEEPFAKE logit).
- Visual 2D FFT spectrum maps, facial landmark overlays, audio spectrograms, and temporal timelines.
- Structured per-finding explanations answering:
  1. What was detected?
  2. Which module detected it?
  3. Why was it considered suspicious (or consistent)?
  4. How reliable is the finding?
  5. What limitations apply?
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from app.models.hf_vit_detector import HuggingFaceViTDeepfakeDetector
from app.schemas import (
    AdaptiveRoutingDecision,
    DeepfakeModelOutput,
    ExplainableEvidenceItem,
    ForensicArtifacts,
    QualityAssessmentResult,
)
from app.utils.media_utils import encode_bgr_thumbnail_data_url


def build_saliency_overlay_data_url(
    image_bgr: np.ndarray,
    detector: HuggingFaceViTDeepfakeDetector,
) -> tuple[Optional[str], Optional[str]]:
    """Generate a genuine PyTorch gradient saliency overlay for the input BGR image."""
    if not detector.is_ready():
        return None, None
    try:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        heatmap = detector.compute_saliency_map(pil_img)
        if heatmap is None:
            return None, None

        h, w = image_bgr.shape[:2]
        hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
        hm_u8 = (np.clip(hm_resized, 0.0, 1.0) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(image_bgr, 0.56, colored, 0.44, 0)
        url = encode_bgr_thumbnail_data_url(blended, max_width=420, jpeg_quality=84)
        method = f"Gradient x Input Saliency ({detector.get_model_info().architecture} — DEEPFAKE logit)"
        return url, method
    except Exception:
        return None, None


def build_forensic_artifacts(
    *,
    representative_bgr: np.ndarray,
    primary_detector: HuggingFaceViTDeepfakeDetector,
    quality: QualityAssessmentResult,
    adaptive_decision: AdaptiveRoutingDecision,
    detection_output: DeepfakeModelOutput,
    frequency_data: Optional[Dict[str, Any]] = None,
    facial_data: Optional[Dict[str, Any]] = None,
    temporal_timeline: Optional[List[Dict[str, Any]]] = None,
    audio_data: Optional[Dict[str, Any]] = None,
) -> ForensicArtifacts:
    """Assemble visual XAI maps and structured 5-question evidence explanations."""
    saliency_url, saliency_method = build_saliency_overlay_data_url(
        representative_bgr, primary_detector
    )

    items: List[ExplainableEvidenceItem] = []

    # 1. Visual / Multi-Model Fusion Evidence
    fusion = detection_output.fusion
    if detection_output.inference_available and fusion is not None:
        if detection_output.prediction == "DEEPFAKE":
            why = (
                f"Fused neural probability reached {(fusion.fused_probabilities.get('DEEPFAKE', 0.0) * 100):.1f}% "
                f"DEEPFAKE across {fusion.models_contributing} pretrained model(s) using '{fusion.strategy}' fusion."
            )
        elif detection_output.prediction == "INCONCLUSIVE":
            why = fusion.inconclusive_reason or "Evidence fell within uncertainty bounds."
        else:
            why = (
                f"Fused neural probability favored REAL ({(fusion.fused_probabilities.get('REAL', 0.0) * 100):.1f}%) "
                f"across {fusion.models_contributing} pretrained model(s)."
            )

        items.append(
            ExplainableEvidenceItem(
                finding_id="xai_visual_fusion",
                what_detected=f"Multi-Model Authenticity Verdict: {detection_output.prediction}",
                detecting_module="Multi-Model Neural Fusion Engine",
                why_suspicious=why,
                reliability_assessment=(
                    f"Effective reliability {fusion.effective_reliability * 100:.0f}% on {quality.quality_classification} media"
                    + (
                        f" (inter-model agreement {fusion.inter_model_agreement * 100:.0f}%)."
                        if fusion.inter_model_agreement is not None
                        else "."
                    )
                ),
                reliability_score=fusion.effective_reliability,
                limitations=(
                    "Neural classifiers can experience domain shift on unseen generative architectures "
                    "or heavily re-encoded social media files."
                ),
            )
        )

    # 2. Frequency-Domain Evidence
    if frequency_data:
        flagged = bool(frequency_data.get("spectral_anomaly_flagged"))
        rel = 0.82 if quality.quality_classification == "HIGH QUALITY" else 0.55
        items.append(
            ExplainableEvidenceItem(
                finding_id="xai_frequency_fft",
                what_detected=(
                    "Elevated High-Frequency Spectral Peaks"
                    if flagged
                    else "Normal Radial Spectral Roll-off"
                ),
                detecting_module="Frequency-Domain Spectral Analysis (2D FFT)",
                why_suspicious=(
                    f"Spectral peak ratio={frequency_data.get('spectral_peak_ratio')} and periodic outlier "
                    f"ratio={frequency_data.get('periodic_outlier_ratio')}. Generative upsamplers can leave "
                    f"periodic peaks in mid/high frequencies."
                    if flagged
                    else f"Spectral peak ratio={frequency_data.get('spectral_peak_ratio')} and roll-off slope="
                    f"{frequency_data.get('spectral_rolloff_slope')} lie within typical natural imaging patterns."
                ),
                reliability_assessment=(
                    "High spectral fidelity (low JPEG/H.264 blocking)."
                    if quality.compression_indicators.blockiness_score < 0.22
                    else "Moderate reliability — lossy compression attenuates high-frequency cues."
                ),
                reliability_score=rel,
                limitations="Sharp synthetic graphics, resizing filters, and aggressive JPEG quantization can also alter FFT peaks.",
            )
        )

    # 3. Facial Landmark / Geometry / Texture Evidence
    if facial_data and (facial_data.get("faces_detected", 0) > 0 or facial_data.get("faces_detected_frames", 0) > 0):
        tex = facial_data.get("texture_artifacts") or {}
        geom = facial_data.get("geometry") or {}
        stab = facial_data.get("landmark_stability") or {}
        anom_parts = []
        if tex.get("texture_mismatch_flagged"):
            anom_parts.append(
                f"face-to-surround sharpness ratio={tex.get('face_to_surround_sharpness_ratio')}"
            )
        if geom.get("geometry_anomaly_flagged"):
            anom_parts.append("unusual eye/mouth landmark proportion")
        if stab.get("instability_flagged"):
            anom_parts.append(f"landmark stability score={stab.get('landmark_stability_score')}/100")

        items.append(
            ExplainableEvidenceItem(
                finding_id="xai_facial_landmarks",
                what_detected=(
                    "Facial Texture / Landmark Inconsistency"
                    if anom_parts
                    else "Consistent Facial Geometry & Boundary Texture"
                ),
                detecting_module=f"Facial Landmark & Texture Module ({facial_data.get('detector_backend', 'YuNet')})",
                why_suspicious=(
                    f"Detected {', '.join(anom_parts)}; face-swap blending often introduces skin-smoothing seams or landmark jitter."
                    if anom_parts
                    else facial_data.get("summary", "Facial geometry and texture fall within normal bounds.")
                ),
                reliability_assessment=(
                    "High face detection confidence."
                    if (facial_data.get("primary_face_confidence") or 0.0) >= 0.8
                    else "Moderate reliability due to lower face detection confidence or pose angle."
                ),
                reliability_score=round(float(facial_data.get("primary_face_confidence") or 0.6), 3),
                limitations="5-point landmark checks do not capture subtle micro-expressions; makeup, lighting, or shallow depth-of-field can alter face/background sharpness ratios.",
            )
        )

    # 4. Audio & Lip-Sync Evidence
    if audio_data and audio_data.get("has_audio_track") and not audio_data.get("is_silent"):
        aud_pred = audio_data.get("neural_prediction")
        lip = audio_data.get("lip_sync") or {}
        if aud_pred:
            items.append(
                ExplainableEvidenceItem(
                    finding_id="xai_audio_voice",
                    what_detected=f"Audio Voice Classification: {aud_pred['prediction']}",
                    detecting_module=f"Audio Deepfake Detector ({aud_pred['model_id']})",
                    why_suspicious=(
                        f"Wav2Vec2 evaluated {audio_data.get('duration_seconds')}s of 16 kHz audio: "
                        f"{aud_pred['fake_probability'] * 100:.1f}% DEEPFAKE / {aud_pred['real_probability'] * 100:.1f}% REAL. "
                        f"Lip-sync check: {lip.get('note', 'not evaluated')}."
                    ),
                    reliability_assessment="Independent of visual resolution/blur; sensitive to loud background music or heavy audio compression.",
                    reliability_score=0.75,
                    limitations="Voice detectors trained on clean speech may degrade on overlapping speakers, music, or noisy recordings.",
                )
            )

    # 5. Temporal / Motion Evidence (when video timeline exists)
    if temporal_timeline and len(temporal_timeline) >= 2:
        mod_map = {m.module_id: m for m in adaptive_decision.module_executions}
        motion_mod = mod_map.get("motion_temporal_analysis")
        if motion_mod and motion_mod.status == "EXECUTED":
            smooth = motion_mod.metrics.get("temporal_smoothness_score", 100.0)
            items.append(
                ExplainableEvidenceItem(
                    finding_id="xai_temporal_motion",
                    what_detected=(
                        "Temporal Motion Smoothness Irregularity"
                        if float(smooth) < 65.0
                        else "Consistent Inter-Frame Optical Flow"
                    ),
                    detecting_module="Motion & Temporal Consistency Analysis (Farneback Optical Flow)",
                    why_suspicious=motion_mod.summary,
                    reliability_assessment="Resilient to low spatial resolution and blur; sensitive to abrupt scene cuts.",
                    reliability_score=0.72,
                    limitations="Hard video edits, jump cuts, and rapid camera pans naturally cause optical flow spikes.",
                )
            )

    return ForensicArtifacts(
        saliency_overlay_data_url=saliency_url,
        saliency_method=saliency_method,
        fft_spectrum_data_url=(frequency_data or {}).get("spectrum_data_url"),
        radial_frequency_profile=(frequency_data or {}).get("radial_profile") or [],
        landmark_overlay_data_url=(facial_data or {}).get("landmark_overlay_data_url"),
        audio_spectrogram_data_url=(audio_data or {}).get("spectrogram_data_url"),
        temporal_timeline=temporal_timeline or [],
        facial_analysis={
            k: v
            for k, v in (facial_data or {}).items()
            if k not in ("landmark_overlay_data_url", "mouth_motion_series")
        },
        audio_analysis={
            k: v
            for k, v in (audio_data or {}).items()
            if k != "spectrogram_data_url"
        },
        explainability_items=items,
    )
