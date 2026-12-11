"""Media upload endpoint with strict format, size, and integrity validation."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import UploadResponse
from app.storage import storage
from app.utils.file_validation import MediaValidationError, validate_and_store_upload

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_media(file: UploadFile = File(...)) -> UploadResponse:
    """Validate and stage an image or video file in temporary storage."""
    # Opportunistic cleanup of expired temporary uploads
    storage.cleanup_expired_uploads()

    content = await file.read()
    try:
        validated = validate_and_store_upload(file.filename, content)
    except MediaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    record = storage.register_upload(
        upload_id=validated.upload_id,
        safe_filename=validated.safe_filename,
        original_filename=validated.original_filename,
        media_type=validated.media_type,
        mime_type=validated.mime_type,
        file_size_bytes=validated.file_size_bytes,
        width=validated.width,
        height=validated.height,
        duration_seconds=validated.duration_seconds,
        fps=validated.fps,
        frame_count=validated.frame_count,
    )
    return UploadResponse(**record)
