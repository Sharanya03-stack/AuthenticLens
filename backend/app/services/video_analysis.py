"""Enhanced video temporal consistency, dense optical-flow, and behavioral tracking modules.

Produces both aggregate metrics and frame-by-frame temporal timelines for the
Forensic Investigation Workspace. Signal telemetry complements genuine neural
models and is never presented as a standalone deepfake probability.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from app.services.preprocessing import ExtractedFrame
from app.utils.media_utils import detect_faces_with_landmarks_bgr


def run_frame_consistency_analysis(frames: List[ExtractedFrame]) -> Dict[str, Any]:
    """Evaluate inter-frame visual, histogram, sharpness stability, and per-frame timeline."""
    if len(frames) < 2:
        return {
            "frame_pairs_evaluated": 0,
            "mean_histogram_similarity": 1.0,
            "mean_pixel_delta": 0.0,
            "sharpness_drift_ratio": 0.0,
            "consistency_score": 100.0,
            "timeline": [],
        }

    hist_sims: List[float] = []
    pixel_deltas: List[float] = []
    sharp_vals: List[float] = []
    timeline: List[Dict[str, Any]] = []

    grays = [cv2.cvtColor(f.image_bgr, cv2.COLOR_BGR2GRAY) for f in frames]
    for g in grays:
        sharp_vals.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))

    timeline.append(
        {
            "frame_index": frames[0].frame_index,
            "timestamp_seconds": frames[0].timestamp_seconds,
            "sharpness": round(sharp_vals[0], 2),
            "histogram_similarity": 1.0,
            "pixel_delta": 0.0,
        }
    )

    for i in range(1, len(grays)):
        prev_g, curr_g = grays[i - 1], grays[i]
        h1 = cv2.calcHist([prev_g], [0], None, [64], [0, 256])
        h2 = cv2.calcHist([curr_g], [0], None, [64], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        sim = max(0.0, min(1.0, (corr + 1.0) / 2.0))
        delta = float(np.mean(np.abs(curr_g.astype(np.float32) - prev_g.astype(np.float32))))
        hist_sims.append(sim)
        pixel_deltas.append(delta)
        timeline.append(
            {
                "frame_index": frames[i].frame_index,
                "timestamp_seconds": frames[i].timestamp_seconds,
                "sharpness": round(sharp_vals[i], 2),
                "histogram_similarity": round(sim, 4),
                "pixel_delta": round(delta, 2),
            }
        )

    mean_sim = float(np.mean(hist_sims))
    mean_delta = float(np.mean(pixel_deltas))
    sharp_drift = float(np.std(sharp_vals)) / (float(np.mean(sharp_vals)) + 1e-6)
    consistency_score = round(
        max(0.0, min(100.0, mean_sim * 80.0 + max(0.0, 20.0 - sharp_drift * 15.0))),
        2,
    )

    return {
        "frame_pairs_evaluated": len(hist_sims),
        "mean_histogram_similarity": round(mean_sim, 4),
        "mean_pixel_delta": round(mean_delta, 2),
        "sharpness_drift_ratio": round(sharp_drift, 3),
        "consistency_score": consistency_score,
        "timeline": timeline,
    }


def run_motion_temporal_analysis(frames: List[ExtractedFrame]) -> Dict[str, Any]:
    """Compute dense Farneback optical flow dynamics and per-transition motion timeline."""
    if len(frames) < 2:
        return {
            "frame_pairs_evaluated": 0,
            "mean_optical_flow_magnitude": 0.0,
            "max_optical_flow_magnitude": 0.0,
            "flow_acceleration_jitter": 0.0,
            "temporal_smoothness_score": 100.0,
            "flow_timeline": [],
            "anomalous_transitions": [],
        }

    resized_grays = []
    for f in frames:
        g = cv2.cvtColor(f.image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if w > 320:
            scale = 320.0 / w
            g = cv2.resize(g, (320, max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        resized_grays.append(g)

    flow_mags: List[float] = []
    flow_timeline: List[Dict[str, Any]] = [
        {
            "frame_index": frames[0].frame_index,
            "timestamp_seconds": frames[0].timestamp_seconds,
            "optical_flow_magnitude": 0.0,
        }
    ]

    for i in range(1, len(resized_grays)):
        flow = cv2.calcOpticalFlowFarneback(
            resized_grays[i - 1],
            resized_grays[i],
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        m_val = float(np.mean(mag))
        flow_mags.append(m_val)
        flow_timeline.append(
            {
                "frame_index": frames[i].frame_index,
                "timestamp_seconds": frames[i].timestamp_seconds,
                "optical_flow_magnitude": round(m_val, 3),
            }
        )

    mean_mag = float(np.mean(flow_mags))
    std_mag = float(np.std(flow_mags))
    if len(flow_mags) >= 2:
        diffs = np.abs(np.diff(flow_mags))
        jitter = float(np.mean(diffs))
    else:
        jitter = 0.0

    # Flag sharp flow spikes (> mean + 2*std and > 3.0 px) as suspicious transitions
    anomalous_transitions = []
    threshold = mean_mag + 2.0 * std_mag
    for i, m_val in enumerate(flow_mags):
        if m_val > max(3.0, threshold):
            anomalous_transitions.append(
                {
                    "frame_index": frames[i + 1].frame_index,
                    "timestamp_seconds": frames[i + 1].timestamp_seconds,
                    "flow_magnitude": round(m_val, 3),
                }
            )

    smoothness = round(max(0.0, min(100.0, 100.0 - jitter * 12.0)), 2)

    return {
        "frame_pairs_evaluated": len(flow_mags),
        "mean_optical_flow_magnitude": round(mean_mag, 3),
        "max_optical_flow_magnitude": round(float(np.max(flow_mags)), 3),
        "flow_acceleration_jitter": round(jitter, 3),
        "temporal_smoothness_score": smoothness,
        "flow_timeline": flow_timeline,
        "anomalous_transitions": anomalous_transitions,
    }


def run_behavioral_face_tracking_analysis(frames: List[ExtractedFrame]) -> Dict[str, Any]:
    """Track primary facial region trajectory and luminance stability across frames using YuNet."""
    centers: List[Tuple[float, float]] = []
    box_areas: List[float] = []
    face_luma: List[float] = []
    frames_with_face = 0

    for f in frames:
        detected = detect_faces_with_landmarks_bgr(f.image_bgr)
        if not detected:
            continue
        frames_with_face += 1
        x, y, w, h = detected[0].bbox
        img_h, img_w = f.image_bgr.shape[:2]
        centers.append(((x + w / 2.0) / max(1, img_w), (y + h / 2.0) / max(1, img_h)))
        box_areas.append((w * h) / float(max(1, img_w * img_h)))
        roi = f.image_bgr[y : y + h, x : x + w]
        if roi.size > 0:
            face_luma.append(float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))))

    total = max(1, len(frames))
    presence_rate = round(frames_with_face / float(total), 3)

    if frames_with_face < 2:
        return {
            "faces_detected_frames": frames_with_face,
            "total_sampled_frames": len(frames),
            "face_presence_rate": presence_rate,
            "trajectory_jitter": None,
            "face_scale_stability": None,
            "note": (
                "Insufficient tracked frontal faces across frames for behavioral trajectory modeling."
            ),
        }

    displacements = [
        float(np.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1]))
        for i in range(1, len(centers))
    ]
    trajectory_jitter = round(
        float(np.std(displacements)) if len(displacements) > 1 else displacements[0], 4
    )
    scale_cv = float(np.std(box_areas)) / (float(np.mean(box_areas)) + 1e-6)
    luma_std = float(np.std(face_luma)) if len(face_luma) > 1 else 0.0

    return {
        "faces_detected_frames": frames_with_face,
        "total_sampled_frames": len(frames),
        "face_presence_rate": presence_rate,
        "trajectory_jitter": trajectory_jitter,
        "face_scale_stability": round(max(0.0, min(100.0, 100.0 - scale_cv * 100.0)), 2),
        "face_luminance_std": round(luma_std, 2),
        "note": "Facial region trajectory and luminance stability measured across tracked frames.",
    }
