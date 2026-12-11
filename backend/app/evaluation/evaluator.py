"""Metric computation engine using scikit-learn and psutil (Phase 7).

Never invents or fabricates numbers: every metric is computed strictly from genuine
ground-truth labels and actual model predictions. When a split contains only one class,
ROC-AUC is honestly reported as None rather than faked.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from app.schemas import ConfusionMatrixData, StrategyMetrics


def get_current_rss_mb() -> float:
    """Measure actual process Resident Set Size (RSS) memory in MB."""
    try:
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def compute_strategy_metrics(
    *,
    strategy_name: str,
    y_true: List[int],
    y_pred_labels: List[str],  # "REAL" | "DEEPFAKE" | "INCONCLUSIVE" | "MODEL NOT CONFIGURED"
    y_fake_scores: List[Optional[float]],
    latencies_ms: List[float],
    peak_memory_mb: float,
) -> StrategyMetrics:
    """Compute genuine classification metrics, confusion matrix, and ROC curve points."""
    total = len(y_true)
    conclusive_idx = [
        i for i, lbl in enumerate(y_pred_labels) if lbl in ("REAL", "DEEPFAKE")
    ]
    inconclusive_count = total - len(conclusive_idx)

    avg_ms = round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0

    if not conclusive_idx:
        return StrategyMetrics(
            strategy_name=strategy_name,
            samples_evaluated=total,
            conclusive_samples=0,
            inconclusive_samples=inconclusive_count,
            accuracy=None,
            precision=None,
            recall=None,
            f1_score=None,
            roc_auc=None,
            fpr=None,
            fnr=None,
            avg_inference_ms=avg_ms,
            peak_memory_mb=round(peak_memory_mb, 2),
            confusion_matrix=ConfusionMatrixData(tp=0, fp=0, tn=0, fn=0),
            roc_curve=[],
        )

    yt_c = [y_true[i] for i in conclusive_idx]
    yp_c = [1 if y_pred_labels[i] == "DEEPFAKE" else 0 for i in conclusive_idx]

    cm = confusion_matrix(yt_c, yp_c, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(yt_c, yp_c))
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt_c, yp_c, average="binary", zero_division=0
    )
    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr_val = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # ROC-AUC computed over ALL samples that produced a genuine probability score (if both classes present)
    scored_pairs = [
        (y_true[i], float(y_fake_scores[i]))  # type: ignore[arg-type]
        for i in range(total)
        if y_fake_scores[i] is not None
    ]
    roc_auc_val: Optional[float] = None
    roc_points: List[Dict[str, float]] = []
    if scored_pairs and len({p[0] for p in scored_pairs}) == 2:
        s_true = [p[0] for p in scored_pairs]
        s_prob = [p[1] for p in scored_pairs]
        roc_auc_val = round(float(roc_auc_score(s_true, s_prob)), 4)
        fpr_arr, tpr_arr, thr_arr = roc_curve(s_true, s_prob)
        # Downsample ROC curve cleanly if > 30 points
        step = max(1, len(fpr_arr) // 25)
        indices = list(range(0, len(fpr_arr), step))
        if (len(fpr_arr) - 1) not in indices:
            indices.append(len(fpr_arr) - 1)
        for idx in indices:
            thr = float(thr_arr[idx])
            roc_points.append(
                {
                    "fpr": round(float(fpr_arr[idx]), 4),
                    "tpr": round(float(tpr_arr[idx]), 4),
                    "threshold": round(min(1.0, max(0.0, thr)), 4) if np.isfinite(thr) else 1.0,
                }
            )

    return StrategyMetrics(
        strategy_name=strategy_name,
        samples_evaluated=total,
        conclusive_samples=len(conclusive_idx),
        inconclusive_samples=inconclusive_count,
        accuracy=round(acc, 4),
        precision=round(float(prec), 4),
        recall=round(float(rec), 4),
        f1_score=round(float(f1), 4),
        roc_auc=roc_auc_val,
        fpr=round(fpr_val, 4),
        fnr=round(fnr_val, 4),
        avg_inference_ms=avg_ms,
        peak_memory_mb=round(peak_memory_mb, 2),
        confusion_matrix=ConfusionMatrixData(tp=tp, fp=fp, tn=tn, fn=fn),
        roc_curve=roc_points,
    )
