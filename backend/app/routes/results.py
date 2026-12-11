"""History, result retrieval, and downloadable report endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response

from app.schemas import AnalysisReport, HistoryResponse
from app.services.report_generator import format_report_markdown
from app.storage import storage

router = APIRouter(prefix="/api", tags=["results"])


@router.get("/history", response_model=HistoryResponse)
async def get_analysis_history(
    limit: int = Query(default=100, ge=1, le=500),
) -> HistoryResponse:
    """Return all past analyses and real-time aggregate dashboard statistics."""
    stats, items = storage.list_history(limit=limit)
    return HistoryResponse(stats=stats, items=items)


@router.get("/results/{analysis_id}", response_model=AnalysisReport)
async def get_analysis_result(analysis_id: str) -> AnalysisReport:
    """Retrieve a complete stored analysis report by its analysis_id."""
    report = storage.get_analysis(analysis_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Analysis report not found.")
    return report


@router.get("/results/{analysis_id}/download")
async def download_analysis_report(
    analysis_id: str,
    format: str = Query(default="json", pattern="^(json|markdown)$"),
) -> Response:
    """Download a stored analysis report as JSON or formatted Markdown."""
    report = storage.get_analysis(analysis_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Analysis report not found.")

    safe_stem = f"deepfake-report-{analysis_id}"
    if format == "markdown":
        md = format_report_markdown(report)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}.md"'},
        )

    return Response(
        content=report.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}.json"'},
    )


@router.delete("/results/{analysis_id}", status_code=204)
async def delete_analysis_result(analysis_id: str) -> Response:
    """Delete a stored analysis report from history."""
    deleted = storage.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis report not found.")
    return Response(status_code=204)
