"""Thread-safe SQLite WAL persistence for analysis history, temp uploads, and async jobs."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DB_PATH, TMP_UPLOAD_DIR, UPLOAD_TTL_SECONDS
from app.schemas import AnalysisReport, AsyncJobStatus, DashboardStats, HistoryItem


class AnalysisStorage:
    """Thread-safe SQLite WAL store for reports, uploads, and background analysis jobs."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._conn = conn
        return self._conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploads (
                    upload_id TEXT PRIMARY KEY,
                    safe_filename TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    duration_seconds REAL,
                    fps REAL,
                    frame_count INTEGER,
                    uploaded_at TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    analyzed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    quality_classification TEXT NOT NULL,
                    composite_quality_score REAL NOT NULL,
                    adaptive_route_name TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence REAL,
                    processing_time_ms REAL NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    job_id TEXT PRIMARY KEY,
                    upload_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    analysis_id TEXT,
                    error TEXT
                )
                """
            )
            conn.commit()

    def register_upload(
        self,
        *,
        upload_id: str,
        safe_filename: str,
        original_filename: str,
        media_type: str,
        mime_type: str,
        file_size_bytes: int,
        width: int,
        height: int,
        duration_seconds: Optional[float],
        fps: Optional[float],
        frame_count: Optional[int],
    ) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO uploads (
                    upload_id, safe_filename, original_filename, media_type,
                    mime_type, file_size_bytes, width, height, duration_seconds,
                    fps, frame_count, uploaded_at, created_ts, analyzed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    upload_id,
                    safe_filename,
                    original_filename,
                    media_type,
                    mime_type,
                    file_size_bytes,
                    width,
                    height,
                    duration_seconds,
                    fps,
                    frame_count,
                    now_iso,
                    now_ts,
                ),
            )
            conn.commit()
        return {
            "upload_id": upload_id,
            "filename": original_filename,
            "media_type": media_type,
            "mime_type": mime_type,
            "file_size_bytes": file_size_bytes,
            "width": width,
            "height": height,
            "duration_seconds": duration_seconds,
            "fps": fps,
            "frame_count": frame_count,
            "uploaded_at": now_iso,
        }

    def get_upload(self, upload_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM uploads WHERE upload_id = ?", (upload_id,)
            ).fetchone()
            return dict(row) if row else None

    def mark_upload_consumed(self, upload_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM uploads WHERE upload_id = ?", (upload_id,))
            conn.commit()

    def cleanup_expired_uploads(self) -> int:
        cutoff = time.time() - UPLOAD_TTL_SECONDS
        removed = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT upload_id, safe_filename FROM uploads WHERE created_ts < ?",
                (cutoff,),
            ).fetchall()
            for row in rows:
                file_path = TMP_UPLOAD_DIR / row["safe_filename"]
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except OSError:
                        pass
                conn.execute("DELETE FROM uploads WHERE upload_id = ?", (row["upload_id"],))
                removed += 1
            conn.commit()
        return removed

    # --- Async Background Job Tracking ---
    def create_job(self, job_id: str, upload_id: str) -> AsyncJobStatus:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_jobs (
                    job_id, upload_id, status, stage, progress_pct,
                    created_at, updated_at, analysis_id, error
                ) VALUES (?, ?, 'QUEUED', 'Queued for analysis', 5, ?, ?, NULL, NULL)
                """,
                (job_id, upload_id, now_iso, now_iso),
            )
            conn.commit()
        return AsyncJobStatus(
            job_id=job_id,
            upload_id=upload_id,
            status="QUEUED",
            stage="Queued for analysis",
            progress_pct=5,
            created_at=now_iso,
            updated_at=now_iso,
        )

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress_pct: Optional[int] = None,
        analysis_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not cur:
                return
            conn.execute(
                """
                UPDATE analysis_jobs
                SET status = ?, stage = ?, progress_pct = ?, updated_at = ?,
                    analysis_id = ?, error = ?
                WHERE job_id = ?
                """,
                (
                    status if status is not None else cur["status"],
                    stage if stage is not None else cur["stage"],
                    progress_pct if progress_pct is not None else cur["progress_pct"],
                    now_iso,
                    analysis_id if analysis_id is not None else cur["analysis_id"],
                    error if error is not None else cur["error"],
                    job_id,
                ),
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[AsyncJobStatus]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return AsyncJobStatus(**dict(row))

    # --- Analysis Reports ---
    def save_analysis(self, report: AnalysisReport) -> None:
        payload = report.model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, created_at, filename, media_type, resolution,
                    file_size_bytes, quality_classification, composite_quality_score,
                    adaptive_route_name, prediction, confidence, processing_time_ms,
                    report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.analysis_id,
                    report.created_at,
                    report.filename,
                    report.media_type,
                    report.resolution,
                    report.file_size_bytes,
                    report.quality_assessment.quality_classification,
                    report.quality_assessment.composite_quality_score,
                    report.adaptive_decision.route_name,
                    report.detection_result.prediction,
                    report.detection_result.confidence,
                    report.processing_time_ms,
                    payload,
                ),
            )
            conn.commit()

    def get_analysis(self, analysis_id: str) -> Optional[AnalysisReport]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
            if not row:
                return None
            return AnalysisReport.model_validate_json(row["report_json"])

    def delete_analysis(self, analysis_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,)
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_history(self, limit: int = 100) -> tuple[DashboardStats, List[HistoryItem]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, created_at, filename, media_type, resolution,
                       file_size_bytes, quality_classification, composite_quality_score,
                       adaptive_route_name, prediction, confidence, processing_time_ms
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            all_rows = conn.execute(
                """
                SELECT media_type, quality_classification, adaptive_route_name,
                       prediction, processing_time_ms
                FROM analyses
                """
            ).fetchall()

        items = [
            HistoryItem(
                analysis_id=r["analysis_id"],
                created_at=r["created_at"],
                filename=r["filename"],
                media_type=r["media_type"],
                resolution=r["resolution"],
                file_size_bytes=r["file_size_bytes"],
                quality_classification=r["quality_classification"],
                composite_quality_score=r["composite_quality_score"],
                adaptive_route_name=r["adaptive_route_name"],
                prediction=r["prediction"],
                confidence=r["confidence"],
                processing_time_ms=r["processing_time_ms"],
            )
            for r in rows
        ]

        total = len(all_rows)
        real_count = sum(1 for r in all_rows if r["prediction"] == "REAL")
        fake_count = sum(1 for r in all_rows if r["prediction"] == "DEEPFAKE")
        inconclusive_count = sum(1 for r in all_rows if r["prediction"] == "INCONCLUSIVE")
        unavailable_count = total - real_count - fake_count - inconclusive_count

        quality_dist = {
            "HIGH QUALITY": 0,
            "MEDIUM QUALITY": 0,
            "LOW QUALITY": 0,
        }
        media_dist = {"image": 0, "video": 0}
        route_dist: Dict[str, int] = {}
        total_time = 0.0

        for r in all_rows:
            q = r["quality_classification"]
            quality_dist[q] = quality_dist.get(q, 0) + 1
            m = r["media_type"]
            media_dist[m] = media_dist.get(m, 0) + 1
            rt = r["adaptive_route_name"]
            route_dist[rt] = route_dist.get(rt, 0) + 1
            total_time += float(r["processing_time_ms"] or 0.0)

        avg_time = round(total_time / total, 2) if total > 0 else 0.0

        stats = DashboardStats(
            total_analyzed=total,
            real_predictions=real_count,
            deepfake_predictions=fake_count,
            inconclusive_predictions=inconclusive_count,
            unavailable_predictions=unavailable_count,
            quality_distribution=quality_dist,
            media_type_distribution=media_dist,
            route_distribution=route_dist,
            average_processing_time_ms=avg_time,
        )
        return stats, items


storage = AnalysisStorage()
