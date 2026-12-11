"""Low-level OpenCV/NumPy image, YuNet face/landmark detection, and thumbnail utilities."""

from __future__ import annotations

import base64
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import YUNET_MODEL_PATH


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    landmarks: Dict[str, Tuple[float, float]]  # right_eye, left_eye, nose_tip, right_mouth, left_mouth


_YUNET_LOCK = threading.Lock()
_YUNET_AVAILABLE: Optional[bool] = None
_YUNET_INSTANCE: Optional[object] = None
_FACE_CASCADE: Optional[object] = None
_FACE_CASCADE_CHECKED: bool = False


def has_yunet_detector() -> bool:
    """Return True if OpenCV FaceDetectorYN and the YuNet ONNX weights are available."""
    global _YUNET_AVAILABLE
    if _YUNET_AVAILABLE is not None:
        return _YUNET_AVAILABLE
    _YUNET_AVAILABLE = hasattr(cv2, "FaceDetectorYN") and YUNET_MODEL_PATH.exists()
    return _YUNET_AVAILABLE


def _get_yunet_instance(pw: int, ph: int, score_threshold: float) -> Optional[object]:
    global _YUNET_INSTANCE
    if _YUNET_INSTANCE is None:
        _YUNET_INSTANCE = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (pw, ph),
            score_threshold,
            0.3,
            5000,
        )
    else:
        _YUNET_INSTANCE.setInputSize((pw, ph))  # type: ignore[attr-defined]
        _YUNET_INSTANCE.setScoreThreshold(score_threshold)  # type: ignore[attr-defined]
    return _YUNET_INSTANCE


def _get_legacy_face_cascade() -> Optional[object]:
    """Fallback Haar cascade loader for OpenCV 4.x builds when YuNet is unavailable."""
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED
    if _FACE_CASCADE_CHECKED:
        return _FACE_CASCADE
    _FACE_CASCADE_CHECKED = True

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        objdetect = getattr(cv2, "objdetect", None)
        cascade_cls = getattr(objdetect, "CascadeClassifier", None)
    if cascade_cls is None:
        return None

    candidates: List[Path] = []
    cv2_data = getattr(cv2, "data", None)
    haarcascades_dir = getattr(cv2_data, "haarcascades", None)
    if haarcascades_dir:
        candidates.append(Path(haarcascades_dir) / "haarcascade_frontalface_default.xml")
    if getattr(cv2, "__file__", None):
        candidates.append(
            Path(cv2.__file__).resolve().parent / "data" / "haarcascade_frontalface_default.xml"
        )

    for cascade_path in candidates:
        if cascade_path.exists():
            try:
                classifier = cascade_cls(str(cascade_path))
                if not classifier.empty():
                    _FACE_CASCADE = classifier
                    return _FACE_CASCADE
            except Exception:
                continue
    return None


def detect_faces_with_landmarks_bgr(
    image_bgr: np.ndarray,
    score_threshold: float = 0.60,
) -> List[DetectedFace]:
    """Detect faces and 5-point facial landmarks via OpenCV 5.0 YuNet (with Haar fallback)."""
    h, w = image_bgr.shape[:2]
    if h < 24 or w < 24:
        return []

    if has_yunet_detector():
        try:
            # Cap inference resolution for fast deterministic detection, then scale coords back
            max_side = max(h, w)
            scale = 1.0
            proc = image_bgr
            if max_side > 640:
                scale = 640.0 / float(max_side)
                proc = cv2.resize(
                    image_bgr,
                    (max(32, int(w * scale)), max(32, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ph, pw = proc.shape[:2]
            with _YUNET_LOCK:
                detector = _get_yunet_instance(pw, ph, score_threshold)
                _, raw_faces = detector.detect(proc)  # type: ignore[attr-defined]

            if raw_faces is None or len(raw_faces) == 0:
                return []

            inv_s = 1.0 / scale
            results: List[DetectedFace] = []
            for row in raw_faces:
                fx = max(0, int(round(float(row[0]) * inv_s)))
                fy = max(0, int(round(float(row[1]) * inv_s)))
                fw = max(1, min(w - fx, int(round(float(row[2]) * inv_s))))
                fh = max(1, min(h - fy, int(round(float(row[3]) * inv_s))))
                landmarks = {
                    "right_eye": (round(float(row[4]) * inv_s, 2), round(float(row[5]) * inv_s, 2)),
                    "left_eye": (round(float(row[6]) * inv_s, 2), round(float(row[7]) * inv_s, 2)),
                    "nose_tip": (round(float(row[8]) * inv_s, 2), round(float(row[9]) * inv_s, 2)),
                    "right_mouth": (round(float(row[10]) * inv_s, 2), round(float(row[11]) * inv_s, 2)),
                    "left_mouth": (round(float(row[12]) * inv_s, 2), round(float(row[13]) * inv_s, 2)),
                }
                conf = round(float(row[14]), 4)
                results.append(DetectedFace(bbox=(fx, fy, fw, fh), confidence=conf, landmarks=landmarks))

            results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
            return results
        except Exception:
            pass

    cascade = _get_legacy_face_cascade()
    if cascade is None:
        return []
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    min_dim = max(24, int(min(h, w) * 0.08))
    faces = cascade.detectMultiScale(  # type: ignore[attr-defined]
        gray,
        scaleFactor=1.15,
        minNeighbors=4,
        minSize=(min_dim, min_dim),
    )
    if len(faces) == 0:
        return []
    results = [
        DetectedFace(bbox=(int(x), int(y), int(fw), int(fh)), confidence=0.75, landmarks={})
        for (x, y, fw, fh) in faces
    ]
    results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
    return results


def detect_faces_bgr(image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Backward-compatible wrapper returning sorted list of (x, y, w, h) bounding boxes."""
    return [f.bbox for f in detect_faces_with_landmarks_bgr(image_bgr)]


def draw_face_landmarks_overlay(
    image_bgr: np.ndarray,
    faces: List[DetectedFace],
) -> np.ndarray:
    """Draw face boxes, 5-point landmarks, and eye-line geometry on a copy of the image."""
    canvas = image_bgr.copy()
    thickness = max(2, int(min(canvas.shape[:2]) / 200))
    radius = max(3, int(min(canvas.shape[:2]) / 120))

    for idx, face in enumerate(faces[:3]):
        x, y, fw, fh = face.bbox
        cv2.rectangle(canvas, (x, y), (x + fw, y + fh), (246, 130, 59), thickness)
        cv2.putText(
            canvas,
            f"Face #{idx + 1} ({face.confidence * 100:.0f}%)",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (246, 180, 96),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
        lm = face.landmarks
        if lm:
            pts = {k: (int(round(v[0])), int(round(v[1]))) for k, v in lm.items()}
            # Draw eye-to-eye axis and mouth axis
            if "right_eye" in pts and "left_eye" in pts:
                cv2.line(canvas, pts["right_eye"], pts["left_eye"], (238, 211, 34), 1, cv2.LINE_AA)
            if "right_mouth" in pts and "left_mouth" in pts:
                cv2.line(canvas, pts["right_mouth"], pts["left_mouth"], (246, 92, 139), 1, cv2.LINE_AA)
            colors = {
                "right_eye": (238, 211, 34),
                "left_eye": (238, 211, 34),
                "nose_tip": (129, 185, 16),
                "right_mouth": (246, 92, 139),
                "left_mouth": (246, 92, 139),
            }
            for k, pt in pts.items():
                cv2.circle(canvas, pt, radius, colors.get(k, (255, 255, 255)), -1, cv2.LINE_AA)
    return canvas


def encode_bgr_thumbnail_data_url(
    image_bgr: np.ndarray,
    max_width: int = 360,
    jpeg_quality: int = 80,
) -> str:
    """Resize a BGR image and encode as a safe inline JPEG data URL."""
    h, w = image_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            image_bgr,
            (max_width, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def draw_bbox_on_copy(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (246, 92, 139),
    label: Optional[str] = None,
) -> np.ndarray:
    """Return a copy of the image with a highlighted bounding box."""
    canvas = image_bgr.copy()
    x, y, w, h = bbox
    thickness = max(2, int(min(canvas.shape[:2]) / 180))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
    if label:
        cv2.putText(
            canvas,
            label,
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def detect_video_audio_track(video_path: Path) -> bool:
    """Inspect MP4/MOV/AVI/WebM container bytes for an audio track header."""
    try:
        with video_path.open("rb") as f:
            head = f.read(512 * 1024)
            f.seek(0, 2)
            size = f.tell()
            tail = b""
            if size > 512 * 1024:
                f.seek(max(0, size - 512 * 1024))
                tail = f.read(512 * 1024)
        blob = head + tail
        if b"soun" in blob or b"mp4a" in blob:
            return True
        if b"auds" in blob:
            return True
        if b"A_OPUS" in blob or b"A_VORBIS" in blob or b"A_AAC" in blob:
            return True
        return False
    except OSError:
        return False
