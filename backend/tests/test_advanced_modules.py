"""Comprehensive tests for Phases 2-9: Fusion, XAI, Audio/FFmpeg, Datasets, Evaluation & Async Jobs."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.datasets.degradation import apply_degradation
from app.datasets.loader import load_dataset_samples
from app.evaluation.evaluator import compute_strategy_metrics
from app.main import app
from app.schemas import IndividualModelPrediction
from app.services.audio_analysis import _get_ffmpeg_executable, run_audio_forensic_analysis
from app.services.facial_analysis import analyze_image_face
from app.services.fusion_engine import fuse_model_predictions
from app.services.image_analysis import run_frequency_domain_analysis
from app.services.preprocessing import PreprocessedImage
from app.services.quality_assessment import assess_image_quality
from app.utils.media_utils import has_yunet_detector


client = TestClient(app)


def _sample_quality(tier: str = "HIGH"):
    if tier == "HIGH":
        arr = np.zeros((720, 1280, 3), dtype=np.uint8)
        for y in range(0, 720, 23):
            for x in range(0, 1280, 23):
                arr[y : y + 23, x : x + 23] = (210, 220, 230) if ((x // 23 + y // 23) % 2 == 0) else (30, 40, 60)
        return assess_image_quality(PreprocessedImage(arr, 1280, 720, 400_000))
    arr = cv2.GaussianBlur(np.full((180, 240, 3), 100, dtype=np.uint8), (15, 15), 5.0)
    return assess_image_quality(PreprocessedImage(arr, 240, 180, 4_000))


def test_fusion_engine_quality_weighting_and_inconclusive() -> None:
    hq = _sample_quality("HIGH")
    lq = _sample_quality("LOW")

    # 1. Strong agreement -> DEEPFAKE
    m1 = IndividualModelPrediction(
        model_key="primary_visual_vit",
        model_id="vit-1",
        architecture="ViT",
        modality="VISUAL",
        status="EXECUTED",
        prediction="DEEPFAKE",
        confidence=0.92,
        real_probability=0.08,
        fake_probability=0.92,
    )
    m2 = IndividualModelPrediction(
        model_key="secondary_visual_swin",
        model_id="swin-1",
        architecture="Swin",
        modality="VISUAL",
        status="EXECUTED",
        prediction="DEEPFAKE",
        confidence=0.86,
        real_probability=0.14,
        fake_probability=0.86,
    )
    res_hq = fuse_model_predictions(models=[m1, m2], quality=hq, strategy="quality_weighted")
    assert res_hq.final_prediction == "DEEPFAKE"
    assert res_hq.models_contributing == 2
    assert res_hq.inter_model_agreement is not None and res_hq.inter_model_agreement > 0.9

    # 2. Strong disagreement under conservative_consensus -> INCONCLUSIVE
    m_disagree = IndividualModelPrediction(
        model_key="secondary_visual_swin",
        model_id="swin-1",
        architecture="Swin",
        modality="VISUAL",
        status="EXECUTED",
        prediction="REAL",
        confidence=0.94,
        real_probability=0.94,
        fake_probability=0.06,
    )
    res_inc = fuse_model_predictions(
        models=[m1, m_disagree], quality=lq, strategy="conservative_consensus"
    )
    assert res_inc.final_prediction == "INCONCLUSIVE"
    assert res_inc.is_inconclusive is True
    assert res_inc.inconclusive_reason is not None

    # 3. No models -> MODEL NOT CONFIGURED
    res_none = fuse_model_predictions(models=[], quality=hq)
    assert res_none.final_prediction == "MODEL NOT CONFIGURED"
    assert res_none.fused_confidence is None


def test_fft_visual_spectrum_and_yunet_facial_module() -> None:
    img = np.zeros((360, 480, 3), dtype=np.uint8)
    for y in range(0, 360, 19):
        for x in range(0, 480, 19):
            img[y : y + 19, x : x + 19] = (200, 210, 220) if ((x // 19 + y // 19) % 2 == 0) else (40, 50, 70)

    freq = run_frequency_domain_analysis(img, include_visual_map=True)
    assert len(freq["radial_profile"]) == 16
    assert freq["spectrum_data_url"].startswith("data:image/jpeg;base64,")
    assert "spectral_rolloff_slope" in freq

    assert has_yunet_detector() is True
    face_res = analyze_image_face(img)
    assert face_res["detector_backend"] == "OpenCV YuNet (5-point landmarks)"
    assert face_res["faces_detected"] == 0


def test_audio_extraction_and_spectrogram_with_real_audio_video() -> None:
    ffmpeg_exe = _get_ffmpeg_executable()
    assert ffmpeg_exe is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_silent = tmp / "silent.mp4"
        wav_path = tmp / "tone.wav"
        vid_audio = tmp / "with_audio.mp4"

        # Create 1s silent video
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = cv2.VideoWriter(str(vid_silent), fourcc, 10.0, (240, 180))
        for i in range(10):
            frame = np.full((180, 240, 3), 50 + i * 5, dtype=np.uint8)
            w.write(frame)
        w.release()

        # Verify silent/no-audio handling
        res_no_audio = run_audio_forensic_analysis(vid_silent)
        assert res_no_audio["has_audio_track"] is False
        assert res_no_audio["model_status"] == "SKIPPED"

        # Synthesize 1.2s audible 440Hz + 880Hz WAV and mux into MP4 via bundled ffmpeg
        sr = 16000
        t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
        sig = (0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 880.0 * t))
        wavfile.write(str(wav_path), sr, (sig * 32767).astype(np.int16))

        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-v",
                "error",
                "-i",
                str(vid_silent),
                "-i",
                str(wav_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(vid_audio),
            ],
            check=False,
        )
        assert proc.returncode == 0 and vid_audio.exists()

        res_audio = run_audio_forensic_analysis(vid_audio)
        assert res_audio["has_audio_track"] is True
        assert res_audio["is_silent"] is False
        assert res_audio["spectrogram_data_url"].startswith("data:image/jpeg;base64,")
        assert res_audio["spectral_metrics"]["spectral_centroid_hz"] > 200.0


def test_leakage_free_dataset_loader_and_evaluator_metrics() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ds_root = Path(tmpdir)
        ds_dir = ds_root / "custom_ds"
        ds_dir.mkdir()

        manifest = ds_dir / "manifest.csv"
        rows = []
        for idx in range(12):
            subj = f"subj_{idx // 2}"  # 2 samples per subject
            lbl = "real" if idx % 2 == 0 else "fake"
            gen = "authentic" if lbl == "real" else ("GenA" if idx < 6 else "GenB")
            fname = f"{subj}_{lbl}_{idx}.png"
            img = np.full((64, 64, 3), 100 + idx * 5, dtype=np.uint8)
            cv2.imwrite(str(ds_dir / fname), img)
            rows.append([fname, lbl, subj, subj, gen, ""])

        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label", "subject_id", "source_video_id", "generator", "split"])
            writer.writerows(rows)

        train_s = load_dataset_samples("custom_ds", split="train", max_samples=50, datasets_root=ds_root)
        val_s = load_dataset_samples("custom_ds", split="val", max_samples=50, datasets_root=ds_root)
        test_s = load_dataset_samples("custom_ds", split="test", max_samples=50, datasets_root=ds_root)

        # Verify strict zero subject-level leakage across splits
        train_ids = {s.subject_id for s in train_s}
        val_ids = {s.subject_id for s in val_s}
        test_ids = {s.subject_id for s in test_s}
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        # Unseen generator holdout check
        holdout = load_dataset_samples(
            "custom_ds", split="all", holdout_generator="GenB", max_samples=50, datasets_root=ds_root
        )
        fake_gens = {s.generator for s in holdout if s.label == 1}
        assert fake_gens == {"GenB"}

        # Degradation transform check
        deg_bgr, deg_bytes = apply_degradation(np.full((480, 640, 3), 120, dtype=np.uint8), "low_resolution")
        assert deg_bgr.shape[0] <= 220 and deg_bytes > 0

        # Real scikit-learn metrics calculation
        metrics = compute_strategy_metrics(
            strategy_name="TestStrategy",
            y_true=[0, 0, 1, 1, 1],
            y_pred_labels=["REAL", "DEEPFAKE", "DEEPFAKE", "DEEPFAKE", "INCONCLUSIVE"],
            y_fake_scores=[0.1, 0.6, 0.9, 0.85, 0.51],
            latencies_ms=[100.0, 110.0, 120.0, 105.0, 115.0],
            peak_memory_mb=256.0,
        )
        assert metrics.conclusive_samples == 4
        assert metrics.inconclusive_samples == 1
        assert metrics.confusion_matrix.tp == 2
        assert metrics.confusion_matrix.fp == 1
        assert metrics.confusion_matrix.tn == 1
        assert metrics.confusion_matrix.fn == 0
        assert metrics.roc_auc is not None and 0.0 <= metrics.roc_auc <= 1.0


def test_security_headers_datasets_endpoint_and_async_job() -> None:
    # Security headers & datasets endpoint
    ds_resp = client.get("/api/datasets")
    assert ds_resp.status_code == 200
    assert ds_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert ds_resp.headers.get("X-Frame-Options") == "DENY"
    assert "X-RateLimit-Remaining" in ds_resp.headers
    catalog = ds_resp.json()
    assert any(d["dataset_id"] == "faceforensics_pp" for d in catalog)
    assert any(d["dataset_id"] == "celeb_df_v2" for d in catalog)

    runs_resp = client.get("/api/evaluation/runs")
    assert runs_resp.status_code == 200

    # Async job execution end-to-end
    img = np.zeros((360, 480, 3), dtype=np.uint8)
    for y in range(0, 360, 23):
        for x in range(0, 480, 23):
            img[y : y + 23, x : x + 23] = (200, 210, 220) if ((x // 23 + y // 23) % 2 == 0) else (35, 45, 65)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    up_resp = client.post(
        "/api/upload",
        files={"file": ("async_test.png", buf.tobytes(), "image/png")},
    )
    assert up_resp.status_code == 201
    upload_id = up_resp.json()["upload_id"]

    job_resp = client.post(
        "/api/analyze/async",
        json={"upload_id": upload_id, "fusion_strategy": "reliability_calibrated"},
    )
    assert job_resp.status_code == 202
    job_id = job_resp.json()["job_id"]

    # Poll until completed
    final_job = None
    for _ in range(90):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()
        if final_job["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.5)

    assert final_job is not None
    assert final_job["status"] == "COMPLETED"
    assert final_job["analysis_id"] is not None

    rep_resp = client.get(f"/api/results/{final_job['analysis_id']}")
    assert rep_resp.status_code == 200
    rep = rep_resp.json()
    assert rep["detection_result"]["fusion"]["strategy"] == "reliability_calibrated"
    assert len(rep["forensic_artifacts"]["explainability_items"]) >= 1
    assert rep["forensic_artifacts"]["saliency_overlay_data_url"] is not None

    # Clean up test record
    client.delete(f"/api/results/{final_job['analysis_id']}")
