"""Independent audio extraction, spectrogram visualization, Wav2Vec2 voice deepfake detection,
and audio-visual lip-sync correlation module.

Extracts 16 kHz mono WAV audio safely via bundled imageio-ffmpeg (without shell execution),
handles silent or audio-less videos cleanly, generates a visual STFT spectrogram, runs genuine
pretrained Wav2Vec2 audio classification when speech is present, and compares short-time audio
energy envelopes against facial mouth-region movement where available.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

from app.models.hf_audio_detector import HuggingFaceAudioDeepfakeDetector
from app.models.registry import model_registry
from app.utils.media_utils import encode_bgr_thumbnail_data_url

logger = logging.getLogger(__name__)


def _get_ffmpeg_executable() -> Optional[str]:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and Path(exe).exists() else None
    except Exception:
        return None


def _extract_wav_16k_mono(video_path: Path) -> Optional[tuple[np.ndarray, int]]:
    """Extract 16 kHz mono PCM WAV from video using bundled ffmpeg binary."""
    ffmpeg_exe = _get_ffmpeg_executable()
    if not ffmpeg_exe:
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        # Safe argument list (shell=False) extracting mono 16kHz PCM audio capped at 30s
        cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-t",
            "30",
            "-f",
            "wav",
            str(tmp_wav),
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size < 100:
            return None

        sr, data = wavfile.read(str(tmp_wav))
        if data.size == 0:
            return None
        if data.ndim > 1:
            data = data.mean(axis=1)

        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            waveform = data.astype(np.float32) / max_val
        else:
            waveform = data.astype(np.float32)
        return waveform, int(sr)
    except Exception as exc:
        logger.debug("Audio extraction failed/absent: %s", exc)
        return None
    finally:
        tmp_wav.unlink(missing_ok=True)


def _generate_spectrogram_visual(
    waveform: np.ndarray,
    sr: int,
) -> tuple[str, Dict[str, Any]]:
    """Compute STFT spectrogram metrics and render a clean colorized PNG data URL."""
    nperseg = min(512, max(64, len(waveform) // 16))
    freqs, times, sxx = spectrogram(waveform, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    log_sxx = np.log10(sxx + 1e-10)

    # Spectral features
    mag = np.sqrt(sxx + 1e-12)
    freq_weights = np.sum(mag, axis=1) + 1e-10
    spectral_centroid_hz = float(np.sum(freqs * freq_weights) / np.sum(freq_weights))

    # High-frequency energy ratio (> 4 kHz vs total; neural vocoders often show bandwidth roll-off)
    hf_mask = freqs >= 4000.0
    hf_ratio = float(np.sum(sxx[hf_mask, :]) / (np.sum(sxx) + 1e-10)) if np.any(hf_mask) else 0.0

    # Spectral flatness (geometric mean / arithmetic mean)
    geo_mean = float(np.exp(np.mean(np.log(sxx + 1e-12))))
    arith_mean = float(np.mean(sxx) + 1e-12)
    spectral_flatness = min(1.0, max(0.0, geo_mean / arith_mean))

    # Render spectrogram with low frequencies at bottom
    flipped = np.flipud(log_sxx)
    p5, p99 = float(np.percentile(flipped, 5)), float(np.percentile(flipped, 99))
    norm = np.clip((flipped - p5) / max(1e-6, p99 - p5), 0.0, 1.0)
    img_u8 = (norm * 255.0).astype(np.uint8)
    resized = cv2.resize(img_u8, (420, 180), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap(resized, cv2.COLORMAP_MAGMA)
    data_url = encode_bgr_thumbnail_data_url(colored, max_width=420, jpeg_quality=85)

    return data_url, {
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "high_freq_above_4khz_ratio": round(hf_ratio, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "time_bins": int(len(times)),
        "freq_bins": int(len(freqs)),
    }


def _compute_av_lip_sync_indicator(
    waveform: np.ndarray,
    sr: int,
    mouth_motion_series: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare short-time audio RMS energy against facial mouth-region motion across timestamps.

    Provides an honest correlation telemetry indicator; requires >= 4 tracked mouth transitions
    and active audio energy.
    """
    if len(mouth_motion_series) < 4:
        return {
            "evaluated": False,
            "correlation": None,
            "status": "INSUFFICIENT_FACE_SAMPLES",
            "note": "Requires at least 4 tracked mouth-motion frame intervals alongside speech audio.",
        }

    audio_vals: List[float] = []
    mouth_vals: List[float] = []
    half_win = int(sr * 0.15)  # 300ms window centered around each frame timestamp

    for item in mouth_motion_series:
        ts = float(item["timestamp_seconds"])
        center = int(ts * sr)
        start = max(0, center - half_win)
        end = min(len(waveform), center + half_win)
        if end - start < 32:
            continue
        rms = float(np.sqrt(np.mean(waveform[start:end] ** 2)))
        audio_vals.append(rms)
        mouth_vals.append(float(item["mouth_motion"]))

    if len(audio_vals) < 4 or np.std(audio_vals) < 1e-6 or np.std(mouth_vals) < 1e-6:
        return {
            "evaluated": False,
            "correlation": None,
            "status": "LOW_SIGNAL_VARIANCE",
            "note": "Audio or mouth-motion variance too low to estimate synchronization correlation.",
        }

    corr = float(np.corrcoef(audio_vals, mouth_vals)[0, 1])
    if np.isnan(corr):
        corr = 0.0

    if corr >= 0.35:
        status = "CONSISTENT"
        note = f"Positive audio-envelope to mouth-motion correlation (r={corr:.2f})."
    elif corr >= 0.05:
        status = "WEAK_CORRELATION"
        note = f"Weak audio-visual energy coupling (r={corr:.2f}); may reflect background music, off-camera speaker, or mild sync drift."
    else:
        status = "POTENTIAL_DESYNC"
        note = f"Low/negative audio-to-mouth correlation (r={corr:.2f}); inspect manually for lip-sync mismatch or non-speech audio."

    return {
        "evaluated": True,
        "correlation": round(corr, 3),
        "samples_compared": len(audio_vals),
        "status": status,
        "note": note,
    }


def run_audio_forensic_analysis(
    video_path: Path,
    mouth_motion_series: Optional[List[Dict[str, Any]]] = None,
    detector: Optional[HuggingFaceAudioDeepfakeDetector] = None,
) -> Dict[str, Any]:
    """Execute independent audio extraction, spectrogram profiling, Wav2Vec2 inference, and lip-sync check."""
    extracted = _extract_wav_16k_mono(video_path)
    if extracted is None:
        return {
            "has_audio_track": False,
            "is_silent": True,
            "duration_seconds": 0.0,
            "sample_rate": None,
            "rms_db": None,
            "spectrogram_data_url": None,
            "spectral_metrics": {},
            "lip_sync": {
                "evaluated": False,
                "correlation": None,
                "status": "NO_AUDIO_TRACK",
                "note": "No decodable audio stream present in media container.",
            },
            "neural_prediction": None,
            "model_status": "SKIPPED",
            "summary": "No audio stream present in uploaded video; audio analysis skipped cleanly.",
        }

    waveform, sr = extracted
    duration = round(len(waveform) / float(sr), 2)
    rms = float(np.sqrt(np.mean(waveform ** 2))) + 1e-10
    rms_db = round(20.0 * float(np.log10(rms)), 2)
    silence_ratio = round(float(np.mean(np.abs(waveform) < 0.004)), 3)
    is_silent = rms < 0.002 or silence_ratio > 0.98

    spec_url, spec_metrics = _generate_spectrogram_visual(waveform, sr)

    if is_silent:
        return {
            "has_audio_track": True,
            "is_silent": True,
            "duration_seconds": duration,
            "sample_rate": sr,
            "rms_db": rms_db,
            "silence_ratio": silence_ratio,
            "spectrogram_data_url": spec_url,
            "spectral_metrics": spec_metrics,
            "lip_sync": {
                "evaluated": False,
                "correlation": None,
                "status": "SILENT_AUDIO",
                "note": "Audio track is effectively silent; lip-sync and voice cloning inference skipped.",
            },
            "neural_prediction": None,
            "model_status": "SKIPPED",
            "summary": f"Audio track detected ({duration}s) but appears silent (RMS {rms_db} dB); voice detector skipped.",
        }

    lip_sync = _compute_av_lip_sync_indicator(waveform, sr, mouth_motion_series or [])

    active_detector = detector or model_registry.audio_detector
    model_info = active_detector.get_model_info()
    neural_pred_dict: Optional[Dict[str, Any]] = None

    if active_detector.is_ready():
        raw_pred = active_detector.predict_waveform(waveform, sampling_rate=sr)
        if raw_pred is not None:
            neural_pred_dict = {
                "model_id": model_info.model_id,
                "architecture": model_info.architecture,
                "prediction": raw_pred.label,
                "confidence": raw_pred.confidence,
                "real_probability": raw_pred.real_probability,
                "fake_probability": raw_pred.fake_probability,
                "raw_label_scores": raw_pred.raw_label_scores,
            }
            model_status = "EXECUTED"
            summary = (
                f"Extracted {duration}s audio (16 kHz mono, RMS {rms_db} dB). "
                f"Wav2Vec2 voice classifier: {raw_pred.label} ({raw_pred.confidence * 100:.1f}% confidence)."
            )
        else:
            model_status = "SKIPPED"
            summary = f"Extracted {duration}s audio, but clip was too short for Wav2Vec2 voice inference."
    else:
        model_status = "MODEL_NOT_CONFIGURED"
        summary = (
            f"Extracted {duration}s audio and generated STFT spectrogram, but pretrained audio model "
            f"({model_info.model_id}) is not configured."
        )

    return {
        "has_audio_track": True,
        "is_silent": False,
        "duration_seconds": duration,
        "sample_rate": sr,
        "rms_db": rms_db,
        "silence_ratio": silence_ratio,
        "spectrogram_data_url": spec_url,
        "spectral_metrics": spec_metrics,
        "lip_sync": lip_sync,
        "neural_prediction": neural_pred_dict,
        "model_status": model_status,
        "model_info": model_info.model_dump(),
        "summary": summary,
    }
