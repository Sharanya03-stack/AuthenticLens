"""Dataset catalog and comparative Fixed vs Adaptive model evaluation endpoints (Phases 6-7)."""

from __future__ import annotations

import asyncio
from typing import List

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response

from app.datasets.registry import list_dataset_catalog
from app.evaluation.experiments import (
    format_evaluation_markdown,
    get_evaluation_run,
    list_evaluation_runs,
    run_comparative_evaluation,
)
from app.schemas import (
    DatasetCatalogEntry,
    EvaluationRequest,
    EvaluationRunReport,
)

router = APIRouter(prefix="/api", tags=["evaluation"])


@router.get("/datasets", response_model=List[DatasetCatalogEntry])
async def get_datasets() -> List[DatasetCatalogEntry]:
    """Return benchmark dataset catalog with official licensing, provenance, and local install status."""
    return list_dataset_catalog()


@router.get("/evaluation/runs", response_model=List[EvaluationRunReport])
async def get_evaluation_runs() -> List[EvaluationRunReport]:
    """List all persisted real evaluation benchmark runs (never fabricated)."""
    return list_evaluation_runs()


@router.get("/evaluation/runs/{run_id}", response_model=EvaluationRunReport)
async def get_evaluation_run_detail(run_id: str) -> EvaluationRunReport:
    """Fetch a single stored evaluation benchmark report."""
    run = get_evaluation_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return run


@router.get("/evaluation/runs/{run_id}/download")
async def download_evaluation_run(
    run_id: str,
    format: str = Query(default="markdown", pattern="^(json|markdown)$"),
) -> Response:
    """Download a comparative evaluation report as Markdown or JSON."""
    run = get_evaluation_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")

    safe_stem = f"aegisq-evaluation-{run.run_id}"
    if format == "markdown":
        return PlainTextResponse(
            content=format_evaluation_markdown(run),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}.md"'},
        )
    return Response(
        content=run.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}.json"'},
    )


@router.post("/evaluation/run", response_model=EvaluationRunReport)
async def trigger_evaluation_run(payload: EvaluationRequest) -> EvaluationRunReport:
    """Run a real Fixed vs Quality-Aware Adaptive evaluation on an installed local dataset."""
    try:
        return await asyncio.to_thread(run_comparative_evaluation, payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed ({type(exc).__name__}): {exc}",
        ) from exc
