# AegisQ Forensics — Quality-Aware Adaptive Deepfake Detection Platform (v2.0)

A research-oriented, full-stack digital media forensics platform built around **Quality-Aware Adaptive Deepfake Detection for Real-World Media**.

Instead of relying on a static single-model classifier, **AegisQ Forensics** measures objective signal fidelity via OpenCV and NumPy, inspects available media modalities, dynamically routes execution across independent detection modules, fuses genuine pretrained neural outputs with quality-conditioned reliability calibration, generates Explainable AI (XAI) visualizations, and benchmarks **Fixed vs Quality-Aware Adaptive** robustness across real-world degradations.

---

## Core Adaptive Forensics Pipeline

```text
MEDIA UPLOAD (Extension, Size, Magic-Byte & Decode Validation + Safe UUID Temp Storage)
   │
   ▼
QUALITY INTELLIGENCE (OpenCV + NumPy)
   ├── Resolution, Laplacian Variance Sharpness, Normalized Blur Score
   ├── 8×8 DCT Compression Blockiness, Immerkaer Noise σ, Dynamic Range, BPP
   └── Video Temporal Consistency, Exposure Stability, Audio Stream Detection
   │
   ▼
QUALITY-AWARE ADAPTIVE DECISION ENGINE (Python)
   ├── HIGH QUALITY   ──▶ Multi-Model Visual (ViT + Swin) + 2D FFT Spectral Map + YuNet Facial Landmarks/Texture (+ Audio if video)
   ├── MEDIUM QUALITY ──▶ Calibrated Visual Ensemble + Frame/Spatial Patch Consistency + Blockiness-Gated FFT + Facial Check (+ Audio if video)
   └── LOW QUALITY    ──▶ Farneback Optical Flow + Temporal Behavior + Reliable Facial Tracking + Audio (Spectrogram/Wav2Vec2/Lip-Sync) + Dampened Visual Reference
   │
   ▼
MULTI-MODEL RESULT FUSION & CALIBRATION
   ├── Strategies: quality_weighted | reliability_calibrated | conservative_consensus
   ├── Excludes heuristic signal telemetry from authenticity probabilities
   └── Returns INCONCLUSIVE on uncertainty band, low reliability, or strong disagreement
   │
   ▼
EXPLAINABLE AI & FORENSIC REPORT
   ├── PyTorch Grad×Input Saliency Heatmap, 2D FFT Spectrum Map, Radial Power Profile
   ├── YuNet 5-Point Facial Landmark Overlay, Frame-Level Temporal Chart, STFT Audio Spectrogram
   └── 5-Question XAI Evidence Log + JSON & Markdown Forensic Export
```

---

## Implemented Modules & Limitations

| Module | Implementation | Genuine Capabilities | Documented Limitations |
|---|---|---|---|
| **Visual Deepfake Detection** | `models/hf_vit_detector.py`, `models/registry.py`, `services/deepfake_model.py` | Primary ViT (`prithivMLmods/Deep-Fake-Detector-v2-Model`) + Secondary Swin (`Organika/sdxl-detector`) cross-architecture verification, Face ROI & 2×2 spatial quadrant scans, frame-level video aggregation | Subject to domain shift on unseen generative architectures; visual reliability degrades under heavy blur/compression. |
| **Frequency-Domain Analysis** | `services/image_analysis.py` | 2D FFT log-magnitude spectrum visual map, 16-bin azimuthal radial power profile, roll-off slope, mid/high-frequency periodic outlier ratio | Heavy JPEG/H.264 compression and resizing filters also perturb spectra; treated strictly as supporting telemetry, not a standalone probability. |
| **Facial & Biological Analysis** | `services/facial_analysis.py`, `utils/media_utils.py` | OpenCV 5.0 native YuNet ONNX face & 5-point landmark detection, eye/nose/mouth proportion geometry, face-to-surround boundary texture ratio, multi-frame landmark jitter, exploratory green-channel rPPG spectrum | 5-point landmarks do not model fine micro-expressions; rPPG is heavily attenuated by sub-sampling and codec compression and is strictly exploratory. |
| **Temporal & Motion Analysis** | `services/video_analysis.py` | Uniform video frame extraction, inter-frame histogram & sharpness consistency, dense Farneback optical flow smoothness & jitter, anomalous transition timestamps | Hard video cuts and rapid camera pans naturally produce optical-flow spikes. |
| **Audio & Lip-Sync Forensics** | `services/audio_analysis.py`, `models/hf_audio_detector.py` | Safe 16 kHz mono WAV extraction via bundled `imageio-ffmpeg`, STFT Magma spectrogram visualization, spectral centroid/bandwidth/flatness, Wav2Vec2 voice deepfake detection (`garystafford/wav2vec2-deepfake-voice-detector`), audio-envelope vs mouth-motion Pearson correlation | Silent or audio-less videos are cleanly skipped. Audio-visual correlation can be lowered by background music or off-camera speakers. |
| **Multi-Model Result Fusion** | `services/fusion_engine.py` | Quality-weighted & logit-temperature-calibrated fusion across genuine neural models; explicit `INCONCLUSIVE` abstention | Heuristic OpenCV/FFT/motion signals are never blended into calibrated authenticity probabilities. |
| **Explainable AI (XAI)** | `services/explainability.py` | Genuine PyTorch Gradient×Input saliency overlays, structured 5-question evidence cards (*What, Module, Why, Reliability, Limitations*) | Model explanations support analyst triage and do **not** constitute definitive forensic proof. |
| **Datasets & Benchmarking** | `datasets/`, `evaluation/` | Official provenance/license catalog (FF++, Celeb-DF v2, DFDC, DeeperForensics-1.0, Local Benchmark), subject/source-video leakage-free splits, unseen-generator holdout, genuine `scikit-learn` + `psutil` Fixed vs Adaptive evaluation | Gated academic datasets are never auto-downloaded; metrics are displayed only from executed local benchmark runs. |

---

## Project Structure

```text
deepfake/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entrypoint, security middleware, /api/health
│   │   ├── config.py                    # Limits, model IDs, fusion defaults, quality thresholds
│   │   ├── schemas.py                   # Complete Pydantic API contracts
│   │   ├── storage.py                   # SQLite WAL persistence (uploads, reports, async jobs)
│   │   ├── models/
│   │   │   ├── base_detector.py         # Abstract detector adapter
│   │   │   ├── hf_vit_detector.py       # Hugging Face ViT/Swin adapter + Grad×Input saliency
│   │   │   ├── hf_audio_detector.py     # Hugging Face Wav2Vec2 audio deepfake adapter
│   │   │   ├── registry.py              # Thread-safe multi-model registry
│   │   │   └── weights/                 # Bundled OpenCV YuNet ONNX weights
│   │   ├── services/
│   │   │   ├── preprocessing.py         # Image & uniform video frame extraction
│   │   │   ├── quality_assessment.py    # OpenCV/NumPy quality metrics & tiering
│   │   │   ├── image_analysis.py        # 2D FFT spectrum map, radial profile, spatial patches
│   │   │   ├── facial_analysis.py       # YuNet landmarks, geometry, texture seam, exploratory rPPG
│   │   │   ├── video_analysis.py        # Inter-frame consistency, Farneback optical flow, behavior
│   │   │   ├── audio_analysis.py        # FFmpeg WAV extraction, STFT spectrogram, Wav2Vec2, lip-sync
│   │   │   ├── deepfake_model.py        # Multi-model inference coordinator
│   │   │   ├── fusion_engine.py         # Quality-aware fusion, calibration, INCONCLUSIVE logic
│   │   │   ├── explainability.py        # Saliency maps & 5-question XAI evidence generator
│   │   │   ├── adaptive_engine.py       # Quality-aware conditional routing engine
│   │   │   └── report_generator.py      # End-to-end orchestrator & Markdown export
│   │   ├── datasets/
│   │   │   ├── registry.py              # Official dataset provenance, terms & local scanner
│   │   │   ├── loader.py                # Leakage-free subject/video grouped split loader
│   │   │   └── degradation.py           # Controlled resolution/blur/JPEG/noise degradations
│   │   ├── evaluation/
│   │   │   ├── evaluator.py             # Genuine scikit-learn metrics, ROC, confusion matrix, RSS
│   │   │   └── experiments.py           # Fixed vs Quality-Aware Adaptive benchmark runner
│   │   ├── routes/
│   │   │   ├── upload.py                # POST /api/upload
│   │   │   ├── analysis.py              # POST /api/analyze, /api/analyze/async, GET /api/jobs/{id}
│   │   │   ├── results.py               # GET /api/history, /api/results/{id}, /download, DELETE
│   │   │   └── evaluation.py            # GET /api/datasets, /api/evaluation/runs, POST /api/evaluation/run
│   │   └── utils/
│   │       ├── file_validation.py       # Extension, size, magic-byte & decode verification
│   │       ├── media_utils.py           # OpenCV YuNet face/landmark detector & overlays
│   │       └── security.py              # Rate limiter, security headers, optional X-API-Key
│   ├── tests/                           # Comprehensive pytest suite
│   └── requirements.txt
├── frontend/                            # React + TypeScript + Tailwind + Recharts (8 forensic pages)
├── scripts/
│   ├── generate_test_media.py           # Generates HIGH/MEDIUM/LOW quality sample media
│   └── prefetch_models.py               # Pre-downloads all 3 Hugging Face models into local cache
└── README.md
```

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime versions, YuNet status, full multi-model registry readiness, quality thresholds |
| `POST` | `/api/upload` | Validates extension, size, magic bytes, and media decodability; returns `upload_id` |
| `POST` | `/api/analyze` | Synchronous full analysis (`{ upload_id, fusion_strategy? }`) |
| `POST` | `/api/analyze/async` | Queues background worker job (returns `202` + `job_id` for live progress polling) |
| `GET` | `/api/jobs/{job_id}` | Returns live progress (`QUEUED`/`RUNNING`/`COMPLETED`/`FAILED`, stage, `%`, `analysis_id`) |
| `GET` | `/api/history` | Persisted analysis history + live aggregate dashboard stats (including `INCONCLUSIVE`) |
| `GET` | `/api/results/{analysis_id}` | Full `AnalysisReport` including fusion, individual models, and XAI artifacts |
| `GET` | `/api/results/{analysis_id}/download?format=json\|markdown` | Downloadable forensic report |
| `DELETE` | `/api/results/{analysis_id}` | Removes record from SQLite |
| `GET` | `/api/datasets` | Benchmark dataset catalog with licensing, provenance, and local install status |
| `GET` | `/api/evaluation/runs` | Lists persisted genuine evaluation benchmark reports |
| `POST` | `/api/evaluation/run` | Executes Fixed vs Quality-Aware Adaptive comparative evaluation on a local dataset |
| `GET` | `/api/evaluation/runs/{run_id}/download?format=json\|markdown` | Downloads comparative evaluation report |

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DEEPFAKE_MODEL_ID` | `prithivMLmods/Deep-Fake-Detector-v2-Model` | Primary pretrained visual Hugging Face model |
| `DEEPFAKE_SECONDARY_MODEL_ID` | `Organika/sdxl-detector` | Secondary Swin visual model for multi-model fusion |
| `DEEPFAKE_AUDIO_MODEL_ID` | `garystafford/wav2vec2-deepfake-voice-detector` | Pretrained Wav2Vec2 audio deepfake model |
| `DEEPFAKE_MODEL_ENABLED` | `true` | Set `false` to test `MODEL NOT CONFIGURED` behavior |
| `DEEPFAKE_SECONDARY_MODEL_ENABLED` | `true` | Enable/disable secondary visual model |
| `DEEPFAKE_AUDIO_MODEL_ENABLED` | `true` | Enable/disable audio deepfake model |
| `DEEPFAKE_MODEL_LOCAL_ONLY` | `false` | Restrict all models strictly to local HF cache |
| `DEEPFAKE_OPTIONAL_MODELS_LOCAL_ONLY` | `true` | Load secondary/audio models from cache only so requests never stall on downloads (run `scripts/prefetch_models.py` to cache them) |
| `AEGISQ_FUSION_STRATEGY` | `quality_weighted` | Default fusion strategy (`quality_weighted`, `reliability_calibrated`, `conservative_consensus`) |
| `MAX_IMAGE_SIZE_MB` / `MAX_VIDEO_SIZE_MB` | `15` / `50` | Maximum upload file sizes |
| `UPLOAD_TTL_SECONDS` | `1800` | Cleanup TTL for abandoned temp uploads |
| `AEGISQ_API_KEY` | *(empty)* | Optional `X-API-Key` header enforcement for `/api/*` endpoints |
| `AEGISQ_RATE_LIMIT_PER_MIN` | `120` | Per-IP sliding-window API rate limit |
| `AEGISQ_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed CORS origins |

---

## Installation & Running Locally

### 1. Backend Setup
```bash
cd backend
pip install -r requirements.txt
```

*(Optional)* Pre-cache all three pretrained Hugging Face models (Primary ViT + Secondary Swin + Audio Wav2Vec2):
```bash
python ../scripts/prefetch_models.py
```

Start the FastAPI backend:
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** to access all 8 views:
1. **Overview Dashboard**
2. **Media Analysis** (with Fusion Strategy selector & Live Async Worker progress)
3. **Quality Intelligence** (with 2D FFT Radial Profile)
4. **Adaptive Engine** (Modalities, Routing Matrix & Per-Module Reliability)
5. **Forensic Workspace** (Grad×Input Saliency, 2D FFT Map, YuNet Facial Landmarks, Temporal Chart, Audio Spectrogram & Lip-Sync)
6. **Detection Report** (Multi-Model Table, Fusion Breakdown, XAI Evidence Log, JSON/Markdown Export)
7. **Analysis History**
8. **Model Evaluation** (Dataset Registry, Fixed vs Adaptive Comparison Table, Confusion Matrices, ROC Curves)

---

## Complete Testing & Benchmark Guide

### 1. Run Full Automated Test Suite
```bash
python -m pytest backend/tests -v
```

### 2. Build Frontend Production Bundle
```bash
npm --prefix frontend run build
```

### 3. Generate Sample Media Covering All Three Quality Tiers
```bash
python scripts/generate_test_media.py
```
Upload files from `sample_media/` in **Media Analysis** to verify `HIGH QUALITY`, `MEDIUM QUALITY`, and `LOW QUALITY` adaptive routing across images and videos.

### 4. Run a Real Fixed vs Adaptive Benchmark Evaluation
Place an authorized labeled image dataset under `datasets/local_benchmark/` with either:
- `real/` and `fake/` subdirectories, **or**
- a `manifest.csv` with columns `filepath,label,subject_id,source_video_id,generator,split`

Then open **Model Evaluation** in the UI (or POST to `/api/evaluation/run`) to run real comparative experiments across `original`, `medium_resolution`, `low_resolution`, `heavy_compression`, and `gaussian_noise` conditions.
