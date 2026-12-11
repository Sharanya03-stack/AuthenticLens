"""End-to-end analysis orchestrator and structured forensic report generator."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

from app.schemas import AnalysisReport, FusionStrategy, MediaType
from app.services.adaptive_engine import execute_adaptive_pipeline_with_artifacts
from app.services.preprocessing import preprocess_image, preprocess_video
from app.services.quality_assessment import assess_image_quality, assess_video_quality
from app.utils.media_utils import encode_bgr_thumbnail_data_url


def run_full_analysis(
    *,
    file_path: Path,
    original_filename: str,
    media_type: MediaType,
    mime_type: str,
    file_size_bytes: int,
    fusion_strategy: Optional[FusionStrategy] = None,
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> AnalysisReport:
    """Execute MEDIA -> QUALITY ASSESSMENT -> ADAPTIVE ROUTING -> MULTI-MODEL FUSION -> XAI REPORT."""
    t0 = time.perf_counter()

    def _emit(stage: str, pct: int) -> None:
        if progress_callback:
            progress_callback(stage, pct)

    preprocessed_image = None
    preprocessed_video = None

    _emit("Preprocessing & Media Decoding", 15)
    if media_type == "image":
        preprocessed_image = preprocess_image(file_path, file_size_bytes)
        _emit("OpenCV/NumPy Quality Assessment", 30)
        quality = assess_image_quality(preprocessed_image)
        preview_thumb = encode_bgr_thumbnail_data_url(preprocessed_image.image_bgr, max_width=420)
        resolution_str = f"{preprocessed_image.width}x{preprocessed_image.height}"
    else:
        preprocessed_video = preprocess_video(file_path, file_size_bytes)
        _emit("OpenCV/NumPy Video Quality & Temporal Assessment", 30)
        quality = assess_video_quality(preprocessed_video)
        mid_frame = preprocessed_video.frames[len(preprocessed_video.frames) // 2].image_bgr
        preview_thumb = encode_bgr_thumbnail_data_url(mid_frame, max_width=420)
        resolution_str = f"{preprocessed_video.width}x{preprocessed_video.height}"

    _emit("Adaptive Routing, Multi-Model Inference & XAI Attribution", 65)
    adaptive_decision, detection_result, forensic_artifacts = execute_adaptive_pipeline_with_artifacts(
        media_type=media_type,
        quality=quality,
        preprocessed_image=preprocessed_image,
        preprocessed_video=preprocessed_video,
        file_path=file_path,
        fusion_strategy=fusion_strategy,
        generate_xai=True,
    )

    _emit("Compiling Forensic Report", 95)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    limitations: List[str] = [
        "Decision-support forensics platform: model scores and visual explanations do NOT constitute definitive legal or forensic proof.",
        "Quality assessment measures signal fidelity strictly for adaptive routing; low media quality does not indicate low authenticity.",
    ]

    if not detection_result.inference_available:
        limitations.append(
            "Pretrained deepfake model weights are not currently loaded (MODEL NOT CONFIGURED); no authenticity prediction was generated."
        )
    if detection_result.prediction == "INCONCLUSIVE":
        limitations.append(
            "Verdict marked INCONCLUSIVE due to uncertainty margin, inter-model disagreement, or severely degraded signal fidelity."
        )
    if quality.quality_classification == "LOW QUALITY":
        limitations.append(
            "LOW QUALITY input reduces visual artifact discernibility; high-frequency cues are attenuated by blur, low resolution, or heavy compression."
        )
    if media_type == "video":
        limitations.append(
            f"Video evaluation uniformly sampled {quality.temporal_indicators.sampled_frames if quality.temporal_indicators else 0} representative frames; very brief single-frame manipulations between sampled timestamps may not be captured."
        )
        aud = forensic_artifacts.audio_analysis
        if aud and aud.get("has_audio_track") and aud.get("model_status") == "MODEL_NOT_CONFIGURED":
            limitations.append(
                "Audio stream was extracted and spectrogram generated, but pretrained Wav2Vec2 voice model weights were not configured."
            )
    else:
        if quality.quality_classification == "LOW QUALITY":
            limitations.append(
                "Static low-quality images lack a temporal axis, preventing motion, optical-flow, and behavioral multi-frame analysis."
            )

    return AnalysisReport(
        analysis_id=uuid.uuid4().hex[:16],
        created_at=datetime.now(timezone.utc).isoformat(),
        filename=original_filename,
        media_type=media_type,
        mime_type=mime_type,
        file_size_bytes=file_size_bytes,
        resolution=resolution_str,
        quality_assessment=quality,
        adaptive_decision=adaptive_decision,
        detection_result=detection_result,
        forensic_artifacts=forensic_artifacts,
        processing_time_ms=elapsed_ms,
        analysis_limitations=limitations,
        preview_thumbnail_data_url=preview_thumb or None,
    )


def format_report_markdown(report: AnalysisReport) -> str:
    """Render a complete AnalysisReport (including multi-model fusion & XAI) as Markdown."""
    q = report.quality_assessment
    a = report.adaptive_decision
    d = report.detection_result
    xai = report.forensic_artifacts

    conf_str = (
        f"{d.confidence * 100:.2f}%"
        if d.inference_available and d.confidence is not None
        else "Unavailable (Model Not Configured)"
    )

    lines = [
        "# AegisQ Forensics — Quality-Aware Adaptive Deepfake Detection Report",
        "",
        f"- **Analysis ID:** `{report.analysis_id}`",
        f"- **Timestamp (UTC):** {report.created_at}",
        f"- **Filename:** `{report.filename}`",
        f"- **Media Type:** {report.media_type.upper()} (`{report.mime_type}`)",
        f"- **Resolution:** {q.resolution_label}",
        f"- **File Size:** {report.file_size_bytes:,} bytes",
        f"- **Processing Time:** {report.processing_time_ms:.2f} ms",
        "",
        "## 1. Final Authenticity Verdict & Multi-Model Fusion",
        "",
        f"- **Final Classification:** **{d.prediction}**",
        f"- **Fused Confidence:** {conf_str}",
        f"- **Primary Model:** `{d.model_info.model_id}` ({d.model_info.architecture})",
    ]
    if d.probabilities:
        lines.append(
            f"- **Fused Probabilities:** REAL = {d.probabilities.get('REAL', 0) * 100:.2f}%, "
            f"DEEPFAKE = {d.probabilities.get('DEEPFAKE', 0) * 100:.2f}%"
        )
    if d.fusion:
        lines.extend(
            [
                f"- **Fusion Strategy:** `{d.fusion.strategy}` (Effective Reliability: {d.fusion.effective_reliability * 100:.0f}%)",
                f"- **Fusion Explanation:** {d.fusion.explanation}",
                f"- **Calibration Note:** {d.fusion.calibration_note}",
            ]
        )

    if d.individual_models:
        lines.extend(["", "### Individual Model Predictions", ""])
        for im in d.individual_models:
            score_txt = (
                f"{im.prediction} ({(im.confidence or 0.0) * 100:.1f}% | cal fake={(im.calibrated_fake_probability or 0.0) * 100:.1f}%)"
                if im.status == "EXECUTED"
                else im.status
            )
            lines.append(
                f"- **{im.model_id}** [`{im.modality}` | `{im.architecture}`]: {score_txt} — {im.note}"
            )

    lines.extend(
        [
            "",
            "## 2. Media Quality Assessment",
            "",
            f"- **Quality Classification:** **{q.quality_classification}** (Composite Score: {q.composite_quality_score}/100)",
            f"- **Sharpness (Laplacian Variance):** {q.laplacian_variance}",
            f"- **Blur Score:** {q.blur_score}/100 ({q.blur_level})",
            f"- **Compression Severity:** {q.compression_indicators.compression_severity} "
            f"(8x8 Blockiness: {q.compression_indicators.blockiness_score}, Noise: {q.compression_indicators.noise_level})",
            f"- **Rationale:** {q.classification_rationale}",
            f"- **Note:** {q.authenticity_disclaimer}",
            "",
            "## 3. Adaptive Detection Routing",
            "",
            f"- **Selected Route:** `{a.route_id}` — {a.route_name}",
            f"- **Detected Modalities:** {', '.join(a.available_modalities)}",
            f"- **Processing Status:** `{a.processing_status}`",
            f"- **Routing Reason:** {a.selection_reason}",
            "",
            "### Module Execution Log",
            "",
        ]
    )

    for m in a.module_executions:
        lines.append(
            f"- **{m.module_name}** [`{m.category}` | `{m.status}` | rel={m.reliability_score:.2f}]: "
            f"{m.summary} *(Reason: {m.selection_reason})*"
        )

    if xai.explainability_items:
        lines.extend(["", "## 4. Explainable AI Evidence Breakdown", ""])
        for item in xai.explainability_items:
            lines.extend(
                [
                    f"### {item.what_detected}",
                    f"- **Detecting Module:** {item.detecting_module}",
                    f"- **Why Flagged / Observed:** {item.why_suspicious}",
                    f"- **Reliability:** {item.reliability_assessment} ({item.reliability_score * 100:.0f}%)",
                    f"- **Limitations:** {item.limitations}",
                    "",
                ]
            )
        lines.append(f"> {xai.forensic_disclaimer}")

    lines.extend(["", "## 5. Analysis Limitations", ""])
    for lim in report.analysis_limitations:
        lines.append(f"- {lim}")

    return "\n".join(lines) + "\n"
