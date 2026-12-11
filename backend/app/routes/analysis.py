"""Synchronous and background async analysis execution endpoints."""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException

from app.config import TMP_UPLOAD_DIR
from app.schemas import AnalysisReport, AnalyzeRequest, AsyncJobStatus, FusionStrategy
from app.services.report_generator import run_full_analysis
from app.storage import storage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["analysis"])

# Bounded worker pool prevents CPU/memory exhaustion under concurrent heavy video analyses
_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="authenticlens-worker")


def shutdown_job_executor(wait: bool = False) -> None:
    """Cleanly shut down the background worker pool on server teardown."""
    _JOB_EXECUTOR.shutdown(wait=wait, cancel_futures=False)


def _resolve_upload_or_404(upload_id: str) -> tuple[Dict, Path]:
    upload = storage.get_upload(upload_id)
    if upload is None:
        raise HTTPException(
            status_code=404,
            detail="Upload not found or already analyzed. Please upload the media file again.",
        )

    file_path = (TMP_UPLOAD_DIR / upload["safe_filename"]).resolve()
    if file_path.parent != TMP_UPLOAD_DIR.resolve() or not file_path.exists():
        storage.mark_upload_consumed(upload_id)
        raise HTTPException(
            status_code=410,
            detail="Uploaded temporary file is no longer available. Please re-upload.",
        )
    return upload, file_path


@router.post("/analyze", response_model=AnalysisReport)
async def analyze_media(payload: AnalyzeRequest) -> AnalysisReport:
    """Run quality-aware adaptive deepfake analysis synchronously and return the full report."""
    upload, file_path = await asyncio.to_thread(_resolve_upload_or_404, payload.upload_id)

    try:
        report = await asyncio.to_thread(
            run_full_analysis,
            file_path=file_path,
            original_filename=upload["original_filename"],
            media_type=upload["media_type"],
            mime_type=upload["mime_type"],
            file_size_bytes=int(upload["file_size_bytes"]),
            fusion_strategy=payload.fusion_strategy,
        )
        await asyncio.to_thread(storage.save_analysis, report)
        return report
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed due to an internal processing error ({type(exc).__name__}).",
        ) from exc
    finally:
        file_path.unlink(missing_ok=True)
        await asyncio.to_thread(storage.mark_upload_consumed, payload.upload_id)


def _execute_background_job(
    job_id: str,
    upload: Dict,
    file_path: Path,
    fusion_strategy: Optional[FusionStrategy],
) -> None:
    try:
        storage.update_job(job_id, status="RUNNING", stage="Initializing pipeline", progress_pct=10)

        def _on_progress(stage: str, pct: int) -> None:
            storage.update_job(job_id, status="RUNNING", stage=stage, progress_pct=pct)

        report = run_full_analysis(
            file_path=file_path,
            original_filename=upload["original_filename"],
            media_type=upload["media_type"],
            mime_type=upload["mime_type"],
            file_size_bytes=int(upload["file_size_bytes"]),
            fusion_strategy=fusion_strategy,
            progress_callback=_on_progress,
        )
        storage.save_analysis(report)
        storage.update_job(
            job_id,
            status="COMPLETED",
            stage="Analysis complete",
            progress_pct=100,
            analysis_id=report.analysis_id,
        )
    except Exception as exc:
        logger.exception("Background analysis job %s failed", job_id)
        storage.update_job(
            job_id,
            status="FAILED",
            stage="Processing failed",
            error=f"Analysis failed ({type(exc).__name__}): {exc}",
        )
    finally:
        file_path.unlink(missing_ok=True)
        storage.mark_upload_consumed(upload["upload_id"])


@router.post("/analyze/async", response_model=AsyncJobStatus, status_code=202)
async def analyze_media_async(payload: AnalyzeRequest) -> AsyncJobStatus:
    """Queue a background analysis job (ideal for larger videos) and poll via GET /api/jobs/{job_id}."""
    upload, file_path = await asyncio.to_thread(_resolve_upload_or_404, payload.upload_id)
    job_id = uuid.uuid4().hex[:16]
    job = await asyncio.to_thread(storage.create_job, job_id, payload.upload_id)
    _JOB_EXECUTOR.submit(
        _execute_background_job,
        job_id,
        upload,
        file_path,
        payload.fusion_strategy,
    )
    return job


@router.get("/jobs/{job_id}", response_model=AsyncJobStatus)
async def get_job_status(job_id: str) -> AsyncJobStatus:
    """Return live progress and completion status of a background analysis job without blocking the event loop."""
    job = await asyncio.to_thread(storage.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return job
