"""Multi-Model Result Fusion & Quality-Aware Reliability Calibration Module (Phase 4).

Combines ONLY genuine neural model predictions (never blending unrelated heuristic
signal scores into fake probabilities). Supports configurable fusion strategies:
  - quality_weighted: Weights each model by its modality & quality-tier reliability.
  - reliability_calibrated: Applies quality-conditioned logit temperature shrinkage
    toward 0.50 to account for epistemic degradation on blurry/compressed media.
  - conservative_consensus: Requires strong agreement across available models; flags
    INCONCLUSIVE on inter-model disagreement or low effective reliability.

Explicitly returns INCONCLUSIVE when evidence is insufficient or uncertain rather
than forcing a binary REAL/DEEPFAKE classification.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from app.config import DEFAULT_FUSION_STRATEGY
from app.schemas import (
    FusionResult,
    FusionStrategy,
    IndividualModelPrediction,
    QualityAssessmentResult,
)


def _clamp_prob(p: float) -> float:
    return min(0.999, max(0.001, float(p)))


def _temperature_calibrate_prob(prob: float, temperature: float) -> float:
    """Apply logit temperature scaling (T > 1 softens overconfident probabilities toward 0.5)."""
    p = _clamp_prob(prob)
    logit = math.log(p / (1.0 - p))
    scaled = logit / max(0.5, float(temperature))
    return 1.0 / (1.0 + math.exp(-scaled))


def _modality_reliability_and_temperature(
    model: IndividualModelPrediction,
    quality: QualityAssessmentResult,
) -> tuple[float, float, str]:
    """Compute base reliability weight and calibration temperature given input quality."""
    tier = quality.quality_classification
    comp = quality.compression_indicators.compression_severity

    if model.modality == "AUDIO":
        # Audio deepfake reliability is independent of visual blur/resolution
        return 0.78, 1.15, "Speech audio modality (unaffected by visual degradation)"

    # Visual models: reliability scales with signal fidelity & model specialization
    is_primary = "primary" in model.model_key
    if tier == "HIGH QUALITY":
        base_w = 0.88 if is_primary else 0.55
        temp = 1.05 if is_primary else 1.25
        note = "High-resolution sharp signal preserves visual discriminative features"
    elif tier == "MEDIUM QUALITY":
        base_w = 0.68 if is_primary else 0.42
        temp = 1.30 if comp != "HIGH" else 1.55
        note = "Moderate degradation attenuates fine textures; confidence softened via temperature scaling"
    else:
        # LOW QUALITY: visual reliability reduced substantially; never assume fake
        base_w = 0.38 if is_primary else 0.22
        temp = 2.05
        note = "LOW QUALITY visual signal strongly attenuates neural reliability; heavy temperature dampening applied"

    return base_w, temp, note


def fuse_model_predictions(
    *,
    models: List[IndividualModelPrediction],
    quality: QualityAssessmentResult,
    strategy: Optional[FusionStrategy] = None,
) -> FusionResult:
    """Combine genuine neural predictions into an explainable, reliability-aware verdict."""
    active_strategy: FusionStrategy = strategy or DEFAULT_FUSION_STRATEGY  # type: ignore[assignment]
    executed = [m for m in models if m.status == "EXECUTED" and m.fake_probability is not None]

    if not executed:
        return FusionResult(
            strategy=active_strategy,
            final_prediction="MODEL NOT CONFIGURED",
            fused_confidence=None,
            fused_probabilities={},
            effective_reliability=0.0,
            models_contributing=0,
            inter_model_agreement=None,
            is_inconclusive=False,
            inconclusive_reason="No pretrained neural models were available to produce authenticity predictions.",
            explanation=(
                "Multi-model fusion could not run because no genuine pretrained neural detectors "
                "returned predictions. Heuristic signal metrics are intentionally excluded from authenticity verdicts."
            ),
            weight_breakdown=[],
            calibration_note="No calibrated probabilities produced.",
        )

    weight_breakdown: List[Dict[str, Any]] = []
    weighted_fake_sum = 0.0
    total_weight = 0.0
    reliability_scores: List[float] = []
    raw_fake_probs: List[float] = []

    for m in executed:
        base_w, temp, rel_reason = _modality_reliability_and_temperature(m, quality)
        raw_fake = float(m.fake_probability)  # type: ignore[arg-type]
        raw_fake_probs.append(raw_fake)

        if active_strategy == "reliability_calibrated":
            cal_fake = _temperature_calibrate_prob(raw_fake, temp)
            eff_w = base_w * (0.5 + abs(cal_fake - 0.5))
        elif active_strategy == "conservative_consensus":
            cal_fake = _temperature_calibrate_prob(raw_fake, temp * 1.15)
            eff_w = base_w
        else:  # quality_weighted (default)
            # Mild calibration only on degraded media so HIGH QUALITY keeps clean model probs
            mild_t = 1.0 if quality.quality_classification == "HIGH QUALITY" else temp * 0.85
            cal_fake = _temperature_calibrate_prob(raw_fake, mild_t)
            eff_w = base_w

        m.reliability_weight = round(eff_w, 4)
        m.calibrated_fake_probability = round(cal_fake, 4)

        weighted_fake_sum += eff_w * cal_fake
        total_weight += eff_w
        reliability_scores.append(base_w)

        weight_breakdown.append(
            {
                "model_key": m.model_key,
                "model_id": m.model_id,
                "modality": m.modality,
                "raw_fake_prob": round(raw_fake, 4),
                "calibrated_fake_prob": round(cal_fake, 4),
                "raw_weight": round(eff_w, 4),
                "reliability_reason": rel_reason,
            }
        )

    # Normalize relative contribution percentages for explainability
    for entry in weight_breakdown:
        entry["normalized_weight"] = round(entry["raw_weight"] / max(1e-6, total_weight), 4)

    fused_fake = weighted_fake_sum / max(1e-6, total_weight)
    fused_real = max(0.0, 1.0 - fused_fake)
    effective_reliability = round(min(1.0, max(reliability_scores)), 3)

    # Measure inter-model agreement when >= 2 genuine models executed
    agreement: Optional[float] = None
    if len(raw_fake_probs) >= 2:
        spread = max(raw_fake_probs) - min(raw_fake_probs)
        agreement = round(max(0.0, 1.0 - spread), 3)

    # Uncertainty / Inconclusive Decision Logic
    inconclusive_reasons: List[str] = []
    uncertainty_margin = 0.08 if active_strategy != "conservative_consensus" else 0.14

    if abs(fused_fake - 0.5) < uncertainty_margin:
        inconclusive_reasons.append(
            f"Fused probability ({fused_fake * 100:.1f}% fake) falls within the uncertainty band "
            f"({(0.5 - uncertainty_margin) * 100:.0f}%-{(0.5 + uncertainty_margin) * 100:.0f}%)."
        )

    if agreement is not None and agreement < 0.45:
        if active_strategy == "conservative_consensus" or quality.quality_classification == "LOW QUALITY":
            inconclusive_reasons.append(
                f"Substantial inter-model disagreement (agreement {agreement * 100:.1f}%) across detectors."
            )

    if (
        quality.quality_classification == "LOW QUALITY"
        and effective_reliability < 0.45
        and abs(fused_fake - 0.5) < 0.18
    ):
        inconclusive_reasons.append(
            "Severely degraded visual quality with no corroborating audio modality and weak decision margin."
        )

    is_inconclusive = len(inconclusive_reasons) > 0

    if is_inconclusive:
        final_pred = "INCONCLUSIVE"
        fused_conf = round(max(fused_fake, fused_real), 4)
        explanation = (
            f"Returned INCONCLUSIVE under '{active_strategy}' fusion across {len(executed)} model(s): "
            + " ".join(inconclusive_reasons)
        )
    elif fused_fake >= 0.5:
        final_pred = "DEEPFAKE"
        fused_conf = round(fused_fake, 4)
        explanation = (
            f"Fused {len(executed)} genuine neural model(s) via '{active_strategy}' strategy "
            f"on {quality.quality_classification} media -> DEEPFAKE ({fused_conf * 100:.1f}% fused score; "
            f"effective reliability {effective_reliability * 100:.0f}%)."
        )
    else:
        final_pred = "REAL"
        fused_conf = round(fused_real, 4)
        explanation = (
            f"Fused {len(executed)} genuine neural model(s) via '{active_strategy}' strategy "
            f"on {quality.quality_classification} media -> REAL ({fused_conf * 100:.1f}% fused score; "
            f"effective reliability {effective_reliability * 100:.0f}%)."
        )

    calibration_note = (
        "Heuristic OpenCV/FFT/optical-flow metrics are excluded from the probability calculation "
        "and reported separately as forensic telemetry. Logit temperature scaling is applied based "
        "on measured media quality to prevent overconfident scores on degraded inputs."
    )

    return FusionResult(
        strategy=active_strategy,
        final_prediction=final_pred,  # type: ignore[arg-type]
        fused_confidence=fused_conf,
        fused_probabilities={
            "REAL": round(fused_real, 4),
            "DEEPFAKE": round(fused_fake, 4),
        },
        effective_reliability=effective_reliability,
        models_contributing=len(executed),
        inter_model_agreement=agreement,
        is_inconclusive=is_inconclusive,
        inconclusive_reason=" ".join(inconclusive_reasons) if inconclusive_reasons else None,
        explanation=explanation,
        weight_breakdown=weight_breakdown,
        calibration_note=calibration_note,
    )
