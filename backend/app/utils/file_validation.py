"""Strict media upload validation, sanitization, and magic-byte verification."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
from PIL import Image, UnidentifiedImageError

from app.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    TMP_UPLOAD_DIR,
)


class MediaValidationError(Exception):
    """Raised when uploaded media violates security, size, or integrity checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ValidatedUpload:
    upload_id: str
    safe_filename: str
    file_path: Path
    original_filename: str
    media_type: str  # "image" | "video"
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_display_filename(raw_name: Optional[str]) -> str:
    """Return a clean display-only filename stripped of directory components."""
    base = Path(raw_name or "uploaded_media").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_media"
    return cleaned[:120]


def _detect_magic_category(header: bytes) -> Optional[tuple[str, str]]:
    """Inspect leading magic bytes to verify genuine image or video container."""
    if len(header) < 12:
        return None
    # Images
    if header.startswith(b"\xff\xd8\xff"):
        return ("image", "image/jpeg")
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("image", "image/png")
    if header.startswith(b"BM"):
        return ("image", "image/bmp")
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ("image", "image/webp")
    # Videos
    if header[4:8] == b"ftyp":
        return ("video", "video/mp4")
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return ("video", "video/x-msvideo")
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ("video", "video/webm")
    return None


def validate_and_store_upload(
    raw_filename: Optional[str],
    content: bytes,
) -> ValidatedUpload:
    """Validate file extension, size, magic bytes, and structural decodability.

    Saves to a safe UUID-named temporary file and cleans up immediately on error.
    """
    if not content:
        raise MediaValidationError("Uploaded file is empty.", status_code=400)

    display_name = sanitize_display_filename(raw_filename)
    ext = Path(display_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise MediaValidationError(
            f"Unsupported file extension '{ext or 'none'}'. "
            f"Allowed formats: images ({', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}) "
            f"and videos ({', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}).",
            status_code=415,
        )

    expected_type = "image" if ext in ALLOWED_IMAGE_EXTENSIONS else "video"
    max_bytes = MAX_IMAGE_SIZE_BYTES if expected_type == "image" else MAX_VIDEO_SIZE_BYTES
    if len(content) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise MediaValidationError(
            f"File exceeds maximum allowed size for {expected_type} uploads ({limit_mb} MB).",
            status_code=413,
        )

    magic = _detect_magic_category(content[:32])
    if magic is None:
        raise MediaValidationError(
            "File signature does not match a supported image or video format.",
            status_code=415,
        )
    magic_type, detected_mime = magic
    if magic_type != expected_type:
        raise MediaValidationError(
            f"File extension '{ext}' does not match actual media content ({detected_mime}).",
            status_code=415,
        )

    upload_id = uuid.uuid4().hex
    safe_filename = f"{upload_id}{ext}"
    dest_path = (TMP_UPLOAD_DIR / safe_filename).resolve()

    # Guard against any path traversal even though upload_id is UUID hex
    if dest_path.parent != TMP_UPLOAD_DIR.resolve():
        raise MediaValidationError("Invalid storage destination.", status_code=500)

    dest_path.write_bytes(content)

    try:
        if expected_type == "image":
            width, height = _verify_image_file(dest_path)
            return ValidatedUpload(
                upload_id=upload_id,
                safe_filename=safe_filename,
                file_path=dest_path,
                original_filename=display_name,
                media_type="image",
                mime_type=detected_mime,
                file_size_bytes=len(content),
                width=width,
                height=height,
            )
        else:
            width, height, duration, fps, frame_count = _verify_video_file(dest_path)
            return ValidatedUpload(
                upload_id=upload_id,
                safe_filename=safe_filename,
                file_path=dest_path,
                original_filename=display_name,
                media_type="video",
                mime_type=detected_mime,
                file_size_bytes=len(content),
                width=width,
                height=height,
                duration_seconds=duration,
                fps=fps,
                frame_count=frame_count,
            )
    except MediaValidationError:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise MediaValidationError(
            "Uploaded media appears corrupted or unreadable.",
            status_code=422,
        )


def _verify_image_file(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = img.convert("RGB")
            width, height = img.size
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise MediaValidationError(
            "Corrupted or unreadable image file.", status_code=422
        ) from exc

    if width < 16 or height < 16:
        raise MediaValidationError(
            "Image dimensions are too small for analysis (minimum 16x16).",
            status_code=422,
        )
    return int(width), int(height)


def _verify_video_file(path: Path) -> tuple[int, int, float, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise MediaValidationError(
            "Unable to open video container; file may be corrupted or use an unsupported codec.",
            status_code=422,
        )
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise MediaValidationError(
                "Video contains no decodable frames.", status_code=422
            )
        height, width = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 24.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            # Count frames safely up to a reasonable cap for streams lacking header metadata
            count = 1
            while count < 600:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            frame_count = count
        duration = round(frame_count / fps, 2) if fps > 0 else 0.0
        return int(width), int(height), duration, round(fps, 2), frame_count
    finally:
        cap.release()
