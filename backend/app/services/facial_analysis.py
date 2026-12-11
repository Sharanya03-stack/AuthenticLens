"""Independent facial landmark, geometry, texture-artifact, and exploratory rPPG analysis module.

Uses OpenCV 5.0 YuNet 5-point facial landmarks (eyes, nose tip, mouth corners) to evaluate:
1. Face-region texture vs surrounding boundary sharpness ratio (face-swap blending seam cue).
2. Facial geometry symmetry (eye-line alignment, nose centering, mouth-to-interocular ratio).
3. Multi-frame landmark trajectory smoothness and inter-ocular scale stability.
4. Exploratory green-channel photoplethysmography (rPPG) spectral SNR on multi-frame faces
   (explicitly labeled as exploratory biological telemetry, not forensic proof).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.services.preprocessing import ExtractedFrame
from app.utils.media_utils import (
    DetectedFace,
    detect_faces_with_landmarks_bgr,
    draw_face_landmarks_overlay,
    encode_bgr_thumbnail_data_url,
    has_yunet_detector,
)


def _compute_geometry_metrics(face: DetectedFace) -> Dict[str, Any]:
    lm = face.landmarks
    if not lm or not all(k in lm for k in ("right_eye", "left_eye", "nose_tip", "right_mouth", "left_mouth")):
        return {}
    re = np.array(lm["right_eye"], dtype=np.float64)
    le = np.array(lm["left_eye"], dtype=np.float64)
    nose = np.array(lm["nose_tip"], dtype=np.float64)
    rm = np.array(lm["right_mouth"], dtype=np.float64)
    lm_pt = np.array(lm["left_mouth"], dtype=np.float64)

    iod = float(np.linalg.norm(le - re)) + 1e-6
    mouth_w = float(np.linalg.norm(lm_pt - rm))
    eye_mid = 0.5 * (re + le)
    mouth_mid = 0.5 * (rm + lm_pt)
    face_axis_h = float(np.linalg.norm(mouth_mid - eye_mid)) + 1e-6

    # Eye-line roll angle in degrees
    eye_tilt_deg = float(math.degrees(math.atan2(le[1] - re[1], le[0] - re[0])))
    # Nose horizontal symmetry relative to eye midpoint normalized by inter-ocular distance
    nose_offset_ratio = float(abs(nose[0] - eye_mid[0]) / iod)
    mouth_to_eye_ratio = float(mouth_w / iod)
    vertical_proportion = float(face_axis_h / iod)

    # Flag unusual geometric proportion outside broad anatomical norms (only for near-frontal poses)
    geometry_anomaly = (
        abs(eye_tilt_deg) < 25.0
        and (mouth_to_eye_ratio < 0.45 or mouth_to_eye_ratio > 1.45 or vertical_proportion < 0.55 or vertical_proportion > 1.85)
    )

    return {
        "inter_ocular_px": round(iod, 2),
        "eye_tilt_deg": round(eye_tilt_deg, 2),
        "nose_symmetry_offset": round(nose_offset_ratio, 3),
        "mouth_to_eye_ratio": round(mouth_to_eye_ratio, 3),
        "vertical_proportion_ratio": round(vertical_proportion, 3),
        "geometry_anomaly_flagged": geometry_anomaly,
    }


def _compute_facial_texture_boundary_ratio(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Compare interior facial texture sharpness against surrounding skin/background halo.

    Face-swapping pipelines frequently produce over-smoothed face interiors or sharp
    blending boundaries relative to the surrounding frame.
    """
    h, w = image_bgr.shape[:2]
    fx, fy, fw, fh = bbox
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    face_roi = gray[fy : fy + fh, fx : fx + fw]
    if face_roi.size < 64:
        return {}

    pad_x, pad_y = max(8, int(fw * 0.35)), max(8, int(fh * 0.35))
    x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
    x1, y1 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
    outer_roi = gray[y0:y1, x0:x1]

    face_lap = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())
    outer_lap = float(cv2.Laplacian(outer_roi, cv2.CV_64F).var()) + 1e-6
    ratio = face_lap / outer_lap

    # High-frequency skin texture smoothness check via noise residual
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    face_noise = float(np.mean(np.abs(cv2.filter2D(face_roi.astype(np.float64), -1, kernel))))
    outer_noise = float(np.mean(np.abs(cv2.filter2D(outer_roi.astype(np.float64), -1, kernel)))) + 1e-6
    noise_ratio = face_noise / outer_noise

    return {
        "face_sharpness_lap": round(face_lap, 2),
        "surround_sharpness_lap": round(outer_lap, 2),
        "face_to_surround_sharpness_ratio": round(ratio, 3),
        "face_to_surround_noise_ratio": round(noise_ratio, 3),
        "texture_mismatch_flagged": ratio < 0.35 or ratio > 3.2 or noise_ratio < 0.45,
    }


def analyze_image_face(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Run independent facial landmark, geometry, and texture analysis on an image."""
    faces = detect_faces_with_landmarks_bgr(image_bgr)
    detector_backend = "OpenCV YuNet (5-point landmarks)" if has_yunet_detector() else "OpenCV Haar Fallback"

    if not faces:
        return {
            "detector_backend": detector_backend,
            "faces_detected": 0,
            "landmarks_available": False,
            "landmark_overlay_data_url": None,
            "geometry": {},
            "texture_artifacts": {},
            "biological_signal": {
                "supported": False,
                "note": "Biological rPPG pulse analysis requires multi-frame video sequences.",
            },
            "summary": "No prominent faces detected in image for facial landmark/texture analysis.",
        }

    primary = faces[0]
    geom = _compute_geometry_metrics(primary)
    tex = _compute_facial_texture_boundary_ratio(image_bgr, primary.bbox)
    overlay_bgr = draw_face_landmarks_overlay(image_bgr, faces)
    overlay_url = encode_bgr_thumbnail_data_url(overlay_bgr, max_width=400, jpeg_quality=84)

    flags = []
    if geom.get("geometry_anomaly_flagged"):
        flags.append("unusual facial landmark proportion")
    if tex.get("texture_mismatch_flagged"):
        flags.append("face-to-background texture/sharpness mismatch")

    summary = (
        f"Detected {len(faces)} face(s) via {detector_backend} (top confidence {primary.confidence * 100:.1f}%). "
        + (f"Flagged: {', '.join(flags)}." if flags else "Facial proportions and boundary texture fall within normal bounds.")
    )

    return {
        "detector_backend": detector_backend,
        "faces_detected": len(faces),
        "primary_face_confidence": primary.confidence,
        "primary_face_bbox": list(primary.bbox),
        "landmarks_available": bool(primary.landmarks),
        "landmark_overlay_data_url": overlay_url,
        "geometry": geom,
        "texture_artifacts": tex,
        "biological_signal": {
            "supported": False,
            "note": "Biological rPPG pulse analysis requires multi-frame video sequences.",
        },
        "summary": summary,
    }


def analyze_video_faces(frames: List[ExtractedFrame], fps: float) -> Dict[str, Any]:
    """Track facial landmarks, geometry stability, texture, and exploratory rPPG across video frames."""
    detector_backend = "OpenCV YuNet (5-point landmarks)" if has_yunet_detector() else "OpenCV Haar Fallback"

    detected_records: List[Tuple[ExtractedFrame, DetectedFace]] = []
    eye_mids: List[Tuple[float, float]] = []
    iods: List[float] = []
    tilts: List[float] = []
    green_means: List[float] = []
    mouth_energies: List[Tuple[float, float]] = []  # (timestamp, mouth ROI delta)
    prev_mouth_roi: Optional[np.ndarray] = None

    for ef in frames:
        faces = detect_faces_with_landmarks_bgr(ef.image_bgr)
        if not faces:
            prev_mouth_roi = None
            continue
        f = faces[0]
        detected_records.append((ef, f))
        h, w = ef.image_bgr.shape[:2]

        # Track landmark geometry
        if f.landmarks and "right_eye" in f.landmarks and "left_eye" in f.landmarks:
            re = f.landmarks["right_eye"]
            le = f.landmarks["left_eye"]
            eye_mids.append(((re[0] + le[0]) / (2.0 * max(1, w)), (re[1] + le[1]) / (2.0 * max(1, h))))
            iod = float(math.hypot(le[0] - re[0], le[1] - re[1])) / float(max(1, w))
            iods.append(iod)
            tilts.append(float(math.degrees(math.atan2(le[1] - re[1], le[0] - re[0]))))

        # Cheek/central face ROI for exploratory green-channel rPPG
        fx, fy, fw, fh = f.bbox
        cx0, cy0 = fx + int(fw * 0.2), fy + int(fh * 0.3)
        cx1, cy1 = fx + int(fw * 0.8), fy + int(fh * 0.7)
        cheek_roi = ef.image_bgr[cy0:cy1, cx0:cx1]
        if cheek_roi.size > 0:
            green_means.append(float(np.mean(cheek_roi[:, :, 1])))

        # Lower-face / mouth ROI motion energy for audio-visual lip-sync correlation
        mx0, my0 = fx + int(fw * 0.2), fy + int(fh * 0.62)
        mx1, my1 = fx + int(fw * 0.8), fy + int(fh * 0.94)
        mouth_roi = ef.image_bgr[my0:my1, mx0:mx1]
        if mouth_roi.size > 0:
            m_gray = cv2.resize(cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY), (48, 24))
            if prev_mouth_roi is not None:
                m_diff = float(np.mean(np.abs(m_gray.astype(np.float32) - prev_mouth_roi.astype(np.float32))))
                mouth_energies.append((ef.timestamp_seconds, round(m_diff, 3)))
            prev_mouth_roi = m_gray

    total = max(1, len(frames))
    presence_rate = round(len(detected_records) / float(total), 3)

    if not detected_records:
        return {
            "detector_backend": detector_backend,
            "faces_detected_frames": 0,
            "total_sampled_frames": len(frames),
            "face_presence_rate": 0.0,
            "landmarks_available": False,
            "landmark_overlay_data_url": None,
            "geometry": {},
            "texture_artifacts": {},
            "landmark_stability": {},
            "mouth_motion_series": [],
            "biological_signal": {
                "supported": False,
                "note": "No tracked faces found across sampled frames.",
            },
            "summary": "No frontal faces detected across sampled video frames.",
        }

    # Pick middle tracked frame for overlay + geometry + texture
    rep_ef, rep_face = detected_records[len(detected_records) // 2]
    geom = _compute_geometry_metrics(rep_face)
    tex = _compute_facial_texture_boundary_ratio(rep_ef.image_bgr, rep_face.bbox)
    overlay_bgr = draw_face_landmarks_overlay(rep_ef.image_bgr, [rep_face])
    overlay_url = encode_bgr_thumbnail_data_url(overlay_bgr, max_width=400, jpeg_quality=84)

    # Landmark trajectory stability
    landmark_stability: Dict[str, Any] = {}
    if len(eye_mids) >= 2:
        disps = [
            float(math.hypot(eye_mids[i][0] - eye_mids[i - 1][0], eye_mids[i][1] - eye_mids[i - 1][1]))
            for i in range(1, len(eye_mids))
        ]
        jitter = float(np.std(disps)) if len(disps) > 1 else disps[0]
        iod_cv = float(np.std(iods)) / (float(np.mean(iods)) + 1e-6)
        tilt_std = float(np.std(tilts))
        stability_score = round(max(0.0, min(100.0, 100.0 - jitter * 450.0 - iod_cv * 80.0)), 2)
        landmark_stability = {
            "tracked_landmark_frames": len(eye_mids),
            "eye_trajectory_jitter": round(jitter, 4),
            "inter_ocular_cv": round(iod_cv, 4),
            "head_tilt_std_deg": round(tilt_std, 2),
            "landmark_stability_score": stability_score,
            "instability_flagged": stability_score < 62.0,
        }

    # Exploratory rPPG biological signal check (requires >= 8 samples & reasonable effective sampling rate)
    bio_signal: Dict[str, Any]
    if len(green_means) >= 8 and len(frames) >= 2:
        duration = max(0.5, frames[-1].timestamp_seconds - frames[0].timestamp_seconds)
        eff_fs = len(green_means) / duration
        if eff_fs >= 2.2:
            sig = np.array(green_means, dtype=np.float64)
            sig = sig - np.mean(sig)
            freqs = np.fft.rfftfreq(len(sig), d=1.0 / eff_fs)
            power = np.abs(np.fft.rfft(sig)) ** 2
            # Physiological cardiac band: 0.75 Hz (45 bpm) to min(2.5 Hz, Nyquist)
            band = (freqs >= 0.75) & (freqs <= min(2.5, eff_fs * 0.48))
            total_p = float(np.sum(power[1:])) + 1e-8
            cardiac_ratio = float(np.sum(power[band])) / total_p if np.any(band) else 0.0
            bio_signal = {
                "supported": True,
                "effective_sample_hz": round(eff_fs, 2),
                "cardiac_band_energy_ratio": round(cardiac_ratio, 3),
                "note": (
                    "Exploratory green-channel rPPG spectral ratio computed across sampled frames. "
                    "Sub-sampled video frames and codec compression heavily attenuate pulse signals; "
                    "not used as a standalone authenticity verdict."
                ),
            }
        else:
            bio_signal = {
                "supported": False,
                "effective_sample_hz": round(eff_fs, 2),
                "note": (
                    "Effective frame sampling rate (<2.2 Hz) is below Nyquist for physiological rPPG pulse estimation."
                ),
            }
    else:
        bio_signal = {
            "supported": False,
            "note": "Requires at least 8 tracked face frames to inspect exploratory rPPG pulse spectrum.",
        }

    summary = (
        f"Tracked facial landmarks in {len(detected_records)}/{len(frames)} sampled frames "
        f"({presence_rate * 100:.0f}% presence) via {detector_backend}."
    )

    return {
        "detector_backend": detector_backend,
        "faces_detected_frames": len(detected_records),
        "total_sampled_frames": len(frames),
        "face_presence_rate": presence_rate,
        "primary_face_confidence": rep_face.confidence,
        "landmarks_available": bool(rep_face.landmarks),
        "landmark_overlay_data_url": overlay_url,
        "geometry": geom,
        "texture_artifacts": tex,
        "landmark_stability": landmark_stability,
        "mouth_motion_series": [
            {"timestamp_seconds": ts, "mouth_motion": mv} for ts, mv in mouth_energies
        ],
        "biological_signal": bio_signal,
        "summary": summary,
    }
