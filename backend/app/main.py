"""FastAPI entrypoint for AuthenticLens — Quality-Aware Adaptive Deepfake Detection."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS, QUALITY_THRESHOLDS, WARMUP_ON_STARTUP
from app.models.registry import model_registry
from app.routes import analysis, evaluation, results, upload
from app.schemas import HealthResponse
from app.storage import storage
from app.utils.media_utils import has_yunet_detector
from app.utils.security import SecurityAndProtectionMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    removed = await asyncio.to_thread(storage.cleanup_expired_uploads)
    if removed:
        logger.info("Cleaned up %d expired temporary upload(s) on startup.", removed)
    if WARMUP_ON_STARTUP:
        await asyncio.to_thread(model_registry.warmup)
    try:
        yield
    finally:
        analysis.shutdown_job_executor(wait=False)


app = FastAPI(
    title="AuthenticLens — Quality-Aware Adaptive Deepfake Detection API",
    description=(
        "Research-oriented digital media forensics platform featuring OpenCV/NumPy quality assessment, "
        "quality-aware adaptive routing, multi-model fusion (ViT + Swin + Wav2Vec2), Explainable AI "
        "visualizations, and Fixed vs Adaptive benchmark evaluation."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(SecurityAndProtectionMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(analysis.router)
app.include_router(results.router)
app.include_router(evaluation.router)


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Report backend runtime health, multi-model registry readiness, and quality thresholds."""
    all_models = await asyncio.to_thread(model_registry.get_all_model_infos)
    primary_info = all_models[0]
    return HealthResponse(
        status="ok",
        service="AuthenticLens — Quality-Aware Adaptive Deepfake Detection API",
        version="2.0.0",
        runtime={
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "yunet_face_landmarks": has_yunet_detector(),
        },
        model=primary_info,
        models_registry=all_models,
        quality_thresholds=QUALITY_THRESHOLDS.to_dict(),
    )
