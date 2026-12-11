"""Fixed Detection vs Quality-Aware Adaptive Detection comparative experiment runner (Phase 7).

Evaluates real local benchmark samples across controlled degradation conditions
(original, medium resolution, low resolution, heavy JPEG compression, Gaussian noise),
comparing:
  1. Fixed Strategy: Raw primary single-model ViT prediction at fixed 0.50 threshold
     without quality assessment, adaptive routing, or reliability calibration.
  2. Quality-Aware Adaptive Strategy: OpenCV quality assessment -> Adaptive routing ->
     Multi-model fusion with quality-conditioned reliability calibration & INCONCLUSIVE abstention.

Persists real JSON experiment artifacts under backend/data/evaluations/ and formats
downloadable Markdown reports. Never fabricates metrics.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from PIL import Image

from app.config import EVAL_RESULTS_DIR
from app.datasets.degradation import CONDITION_DESCRIPTIONS, apply_degradation
from app.datasets.loader import load_dataset_samples
from app.datasets.registry import get_dataset_spec
from app.evaluation.evaluator import compute_strategy_metrics, get_current_rss_mb
from app.models.registry import model_registry
from app.schemas import (
    ConditionComparison,
    EvaluationRequest,
    EvaluationRunReport,
)
from app.services.adaptive_engine import execute_adaptive_pipeline_with_artifacts
from app.services.preprocessing import PreprocessedImage, preprocess_image
from app.services.quality_assessment import assess_image_quality


def run_comparative_evaluation(request: EvaluationRequest) -> EvaluationRunReport:
    """Execute a genuine Fixed vs Quality-Aware Adaptive benchmark on a local dataset."""
    spec = get_dataset_spec(request.dataset_id)
    if spec is None:
        raise ValueError(f"Unknown dataset_id '{request.dataset_id}'.")

    samples = load_dataset_samples(
        request.dataset_id,
        split=request.split,
        holdout_generator=request.holdout_generator,
        max_samples=request.max_samples,
    )
    if len(samples) < 2:
        raise ValueError(
            f"Dataset '{request.dataset_id}' (split='{request.split}') yielded {len(samples)} sample(s); "
            f"at least 2 labeled samples are required for evaluation."
        )

    primary = model_registry.primary_visual
    if not primary.is_ready():
        raise RuntimeError(
            "Primary pretrained deepfake model is not configured/ready. "
            "Cannot execute evaluation without genuine neural weights."
        )

    models_used = [primary.get_model_info().model_id]
    if model_registry.secondary_visual.is_ready():
        models_used.append(model_registry.secondary_visual.get_model_info().model_id)

    # Preload base images once from disk
    loaded_images = []
    for s in samples:
        pre = preprocess_image(s.filepath, s.filepath.stat().st_size)
        loaded_images.append((s, pre))

    condition_results: List[ConditionComparison] = []

    for condition in request.conditions:
        y_true: List[int] = []

        fixed_labels: List[str] = []
        fixed_probs: List[Optional[float]] = []
        fixed_latencies: List[float] = []
        fixed_peak_mem = get_current_rss_mb()

        adaptive_labels: List[str] = []
        adaptive_probs: List[Optional[float]] = []
        adaptive_latencies: List[float] = []
        adaptive_peak_mem = fixed_peak_mem
        tier_counts: Dict[str, int] = {"HIGH QUALITY": 0, "MEDIUM QUALITY": 0, "LOW QUALITY": 0}

        for idx, (sample, base_pre) in enumerate(loaded_images):
            deg_bgr, deg_bytes = apply_degradation(base_pre.image_bgr, condition, seed=42 + idx)
            dh, dw = deg_bgr.shape[:2]
            deg_pre = PreprocessedImage(
                image_bgr=deg_bgr,
                width=dw,
                height=dh,
                file_size_bytes=deg_bytes,
            )
            y_true.append(sample.label)

            # 1. Fixed Detection Strategy (single raw primary ViT, no quality awareness)
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(deg_bgr, cv2.COLOR_BGR2RGB)
            raw_pred = primary.predict_pil_image(Image.fromarray(rgb))
            fixed_latencies.append((time.perf_counter() - t0) * 1000.0)
            fixed_peak_mem = max(fixed_peak_mem, get_current_rss_mb())
            if raw_pred is not None:
                fixed_labels.append(raw_pred.label)
                fixed_probs.append(raw_pred.fake_probability)
            else:
                fixed_labels.append("MODEL NOT CONFIGURED")
                fixed_probs.append(None)

            # 2. Quality-Aware Adaptive Strategy (Quality Assessment -> Adaptive Route -> Calibrated Fusion)
            t1 = time.perf_counter()
            qual = assess_image_quality(deg_pre)
            tier_counts[qual.quality_classification] = tier_counts.get(qual.quality_classification, 0) + 1
            _, det_out, _ = execute_adaptive_pipeline_with_artifacts(
                media_type="image",
                quality=qual,
                preprocessed_image=deg_pre,
                fusion_strategy=request.fusion_strategy,
                generate_xai=False,
            )
            adaptive_latencies.append((time.perf_counter() - t1) * 1000.0)
            adaptive_peak_mem = max(adaptive_peak_mem, get_current_rss_mb())
            adaptive_labels.append(det_out.prediction)
            adaptive_probs.append(det_out.probabilities.get("DEEPFAKE"))

        fixed_metrics = compute_strategy_metrics(
            strategy_name="Fixed Single-Model Strategy",
            y_true=y_true,
            y_pred_labels=fixed_labels,
            y_fake_scores=fixed_probs,
            latencies_ms=fixed_latencies,
            peak_memory_mb=fixed_peak_mem,
        )
        adaptive_metrics = compute_strategy_metrics(
            strategy_name=f"Quality-Aware Adaptive Strategy ({request.fusion_strategy})",
            y_true=y_true,
            y_pred_labels=adaptive_labels,
            y_fake_scores=adaptive_probs,
            latencies_ms=adaptive_latencies,
            peak_memory_mb=adaptive_peak_mem,
        )

        condition_results.append(
            ConditionComparison(
                condition=condition,
                description=CONDITION_DESCRIPTIONS.get(condition, condition),
                fixed_strategy=fixed_metrics,
                adaptive_strategy=adaptive_metrics,
                quality_tier_breakdown=tier_counts,
            )
        )

    summary_notes = [
        f"Evaluated {len(samples)} real labeled samples from '{spec.name}' (split='{request.split}').",
        "All metrics are computed strictly from actual neural inference outputs via scikit-learn and psutil.",
        "Adaptive strategy may mark uncertain degraded samples as INCONCLUSIVE rather than forcing low-reliability guesses; accuracy/F1 are computed over conclusive predictions while ROC-AUC uses all probability scores.",
    ]
    if request.holdout_generator:
        summary_notes.append(f"Unseen-generator holdout applied: '{request.holdout_generator}'.")

    report = EvaluationRunReport(
        run_id=uuid.uuid4().hex[:14],
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset_id=spec.dataset_id,
        dataset_name=spec.name,
        split=request.split,
        holdout_generator=request.holdout_generator,
        fusion_strategy=request.fusion_strategy,
        total_base_samples=len(samples),
        models_used=models_used,
        conditions=condition_results,
        summary_notes=summary_notes,
    )

    out_path = EVAL_RESULTS_DIR / f"{report.run_id}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def list_evaluation_runs() -> List[EvaluationRunReport]:
    runs: List[EvaluationRunReport] = []
    for p in sorted(EVAL_RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            runs.append(EvaluationRunReport.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    runs.sort(key=lambda r: r.created_at, reverse=True)
    return runs


def get_evaluation_run(run_id: str) -> Optional[EvaluationRunReport]:
    # Strict filename validation against traversal
    safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_"))
    p = EVAL_RESULTS_DIR / f"{safe_id}.json"
    if not p.exists():
        return None
    return EvaluationRunReport.model_validate_json(p.read_text(encoding="utf-8"))


def format_evaluation_markdown(run: EvaluationRunReport) -> str:
    lines = [
        "# AegisQ Forensics — Comparative Evaluation Report",
        "",
        f"- **Run ID:** `{run.run_id}`",
        f"- **Timestamp (UTC):** {run.created_at}",
        f"- **Dataset:** {run.dataset_name} (`{run.dataset_id}`, split=`{run.split}`)",
        f"- **Base Samples:** {run.total_base_samples}",
        f"- **Fusion Strategy:** `{run.fusion_strategy}`",
        f"- **Models Evaluated:** {', '.join(run.models_used)}",
        "",
        "## Fixed vs Quality-Aware Adaptive Comparison",
        "",
        "| Condition | Strategy | Conclusive | Inconclusive | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Avg Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "N/A"

    for c in run.conditions:
        for s in (c.fixed_strategy, c.adaptive_strategy):
            lines.append(
                f"| `{c.condition}` | {s.strategy_name} | {s.conclusive_samples}/{s.samples_evaluated} | "
                f"{s.inconclusive_samples} | {_fmt(s.accuracy)} | {_fmt(s.precision)} | {_fmt(s.recall)} | "
                f"{_fmt(s.f1_score)} | {_fmt(s.roc_auc)} | {_fmt(s.fpr)} | {_fmt(s.fnr)} | {s.avg_inference_ms:.1f} |"
            )

    lines.extend(["", "## Notes", ""])
    for n in run.summary_notes:
        lines.append(f"- {n}")
    return "\n".join(lines) + "\n"
