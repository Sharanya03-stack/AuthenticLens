"""End-to-end FastAPI integration tests covering security, upload, analyze, history, and results."""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import TMP_UPLOAD_DIR
from app.main import app


client = TestClient(app)


def _create_png_bytes(width: int, height: int, blur: bool = False) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    step = 23
    for y in range(0, height, step):
        for x in range(0, width, step):
            color = (220, 230, 240) if ((x // step + y // step) % 2 == 0) else (30, 40, 60)
            arr[y : y + step, x : x + step] = color
    if blur:
        arr = cv2.GaussianBlur(arr, (21, 21), 8.0)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _create_mp4_bytes(width: int = 320, height: int = 240, num_frames: int = 12) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, 12.0, (width, height))
        for i in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            cv2.circle(frame, (40 + i * 18, height // 2), 26, (210, 160, 240), -1)
            cv2.rectangle(frame, (20, 20), (width - 20, height - 20), (80, 180, 220), 2)
            writer.write(frame)
        writer.release()
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "opencv" in data["runtime"]
    assert "pytorch" in data["runtime"]
    assert data["model"]["status"] in ("READY", "MODEL_NOT_CONFIGURED")


def test_security_rejects_spoofed_and_unsupported_files() -> None:
    # Unsupported extension
    r1 = client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"MZ\x90\x00not_media", "application/octet-stream")},
    )
    assert r1.status_code == 415

    # Spoofed image extension with text bytes
    r2 = client.post(
        "/api/upload",
        files={"file": ("fake.png", b"this is actually plain text not a png", "image/png")},
    )
    assert r2.status_code == 415

    # Empty file
    r3 = client.post("/api/upload", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert r3.status_code == 400


def test_image_upload_analyze_history_and_cleanup() -> None:
    png_bytes = _create_png_bytes(1280, 720, blur=False)
    up_resp = client.post(
        "/api/upload",
        files={"file": ("../unsafe/high_res_sample.png", png_bytes, "image/png")},
    )
    assert up_resp.status_code == 201
    up = up_resp.json()
    assert up["filename"] == "high_res_sample.png"
    assert up["media_type"] == "image"
    assert up["width"] == 1280
    assert up["height"] == 720
    # Ensure no filesystem paths leak
    assert "tmp_uploads" not in str(up)

    an_resp = client.post("/api/analyze", json={"upload_id": up["upload_id"]})
    assert an_resp.status_code == 200
    report = an_resp.json()
    assert report["quality_assessment"]["quality_classification"] == "HIGH QUALITY"
    assert report["adaptive_decision"]["route_id"] == "ROUTE_HQ_VISUAL_FREQUENCY"
    assert "tmp_uploads" not in str(report)

    # Temp file must have been cleaned up after analysis
    assert not (TMP_UPLOAD_DIR / f"{up['upload_id']}.png").exists()

    # Result retrieval & download
    aid = report["analysis_id"]
    res_resp = client.get(f"/api/results/{aid}")
    assert res_resp.status_code == 200
    assert res_resp.json()["analysis_id"] == aid

    dl_md = client.get(f"/api/results/{aid}/download?format=markdown")
    assert dl_md.status_code == 200
    assert "Quality-Aware Adaptive Deepfake Detection Report" in dl_md.text

    # History contains the record
    hist_resp = client.get("/api/history")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert any(item["analysis_id"] == aid for item in hist["items"])

    # Clean up test record from DB so dashboard stays clean
    del_resp = client.delete(f"/api/results/{aid}")
    assert del_resp.status_code == 204


def test_video_upload_and_analyze() -> None:
    mp4_bytes = _create_mp4_bytes(320, 240, num_frames=12)
    up_resp = client.post(
        "/api/upload",
        files={"file": ("sample_clip.mp4", mp4_bytes, "video/mp4")},
    )
    assert up_resp.status_code == 201
    up = up_resp.json()
    assert up["media_type"] == "video"

    an_resp = client.post("/api/analyze", json={"upload_id": up["upload_id"]})
    assert an_resp.status_code == 200
    report = an_resp.json()
    assert report["media_type"] == "video"
    assert report["quality_assessment"]["temporal_indicators"] is not None

    # Clean up test record
    client.delete(f"/api/results/{report['analysis_id']}")
