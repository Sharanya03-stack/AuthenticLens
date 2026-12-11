"""Enhanced image-level frequency-domain (2D FFT) and spatial patch consistency modules.

Computes genuine 2D FFT log-magnitude spectra, azimuthal radial power profiles,
periodic artifact peaks, visual spectrum heatmaps, and 3x3 spatial noise/sharpness
consistency. Explicitly signal-level telemetry — never presented as a standalone
calibrated deepfake probability.
"""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np

from app.utils.media_utils import encode_bgr_thumbnail_data_url


def run_frequency_domain_analysis(
    image_bgr: np.ndarray,
    include_visual_map: bool = True,
) -> Dict[str, Any]:
    """Perform 2D FFT spectral energy profiling and generate visual spectrum map."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    max_side = max(h, w)
    if max_side > 512:
        scale = 512.0 / max_side
        gray = cv2.resize(
            gray,
            (max(32, int(w * scale)), max(32, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    windowed = (gray.astype(np.float64) - float(np.mean(gray))) * window

    fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
    magnitude = np.log1p(np.abs(fft_shift))

    cy, cx = h / 2.0, w / 2.0
    y_grid, x_grid = np.ogrid[:h, :w]
    radius = np.sqrt((y_grid - cy) ** 2 + (x_grid - cx) ** 2)
    max_r = max(1.0, min(cy, cx))
    norm_r = radius / max_r

    low_mask = norm_r <= 0.25
    mid_mask = (norm_r > 0.25) & (norm_r <= 0.60)
    high_mask = (norm_r > 0.60) & (norm_r <= 1.0)

    total_energy = float(np.sum(magnitude[norm_r <= 1.0])) + 1e-8
    low_ratio = float(np.sum(magnitude[low_mask])) / total_energy
    mid_ratio = float(np.sum(magnitude[mid_mask])) / total_energy
    high_ratio = float(np.sum(magnitude[high_mask])) / total_energy

    hf_vals = magnitude[high_mask]
    hf_median = float(np.median(hf_vals)) + 1e-6
    hf_p99 = float(np.percentile(hf_vals, 99))
    spectral_peak_ratio = round(hf_p99 / hf_median, 3)

    # Compute 16-bin azimuthal radial power spectrum profile for Recharts visualization
    radial_profile: List[Dict[str, float]] = []
    bin_edges = np.linspace(0.0, 1.0, 17)
    for i in range(16):
        mask = (norm_r >= bin_edges[i]) & (norm_r < bin_edges[i + 1])
        mean_val = float(np.mean(magnitude[mask])) if np.any(mask) else 0.0
        radial_profile.append(
            {
                "band": round(float((bin_edges[i] + bin_edges[i + 1]) * 0.5), 3),
                "mean_log_magnitude": round(mean_val, 3),
            }
        )

    # Spectral roll-off slope (linear fit of radial profile log-magnitude vs normalized frequency)
    xs = np.array([p["band"] for p in radial_profile], dtype=np.float64)
    ys = np.array([p["mean_log_magnitude"] for p in radial_profile], dtype=np.float64)
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0

    # Suspicious periodic peak count in mid-to-high frequency band (> median + 4*MAD)
    mh_vals = magnitude[(norm_r > 0.25) & (norm_r <= 0.98)]
    mh_med = float(np.median(mh_vals))
    mh_mad = float(np.median(np.abs(mh_vals - mh_med))) + 1e-6
    outlier_peaks = int(np.sum(mh_vals > mh_med + 4.5 * mh_mad))
    outlier_ratio = round(outlier_peaks / float(max(1, mh_vals.size)), 5)

    spectrum_data_url: str | None = None
    if include_visual_map:
        p2, p995 = float(np.percentile(magnitude, 2)), float(np.percentile(magnitude, 99.5))
        norm_mag = np.clip((magnitude - p2) / max(1e-6, p995 - p2), 0.0, 1.0)
        mag_u8 = (norm_mag * 255.0).astype(np.uint8)
        color_spec = cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO)
        spectrum_data_url = encode_bgr_thumbnail_data_url(color_spec, max_width=360, jpeg_quality=85)

    anomaly_flag = spectral_peak_ratio > 2.35 or outlier_ratio > 0.004
    interpretation = (
        "Elevated high-frequency spectral peaks or periodic anomalies detected; review visual FFT map alongside neural classifiers."
        if anomaly_flag
        else "Azimuthal radial power roll-off lies within typical natural imaging bounds."
    )

    return {
        "low_freq_energy_ratio": round(low_ratio, 4),
        "mid_freq_energy_ratio": round(mid_ratio, 4),
        "high_freq_energy_ratio": round(high_ratio, 4),
        "spectral_peak_ratio": spectral_peak_ratio,
        "spectral_rolloff_slope": round(slope, 3),
        "periodic_outlier_ratio": outlier_ratio,
        "spectral_anomaly_flagged": anomaly_flag,
        "fft_dimensions": f"{w}x{h}",
        "radial_profile": radial_profile,
        "spectrum_data_url": spectrum_data_url,
        "interpretation": interpretation,
    }


def run_spatial_patch_consistency(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Assess spatial consistency across a 3x3 grid of image patches."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    rows, cols = 3, 3
    ph, pw = max(8, h // rows), max(8, w // cols)

    patch_sharpness = []
    patch_noise = []
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)

    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * ph, (r + 1) * ph if r < rows - 1 else h
            x0, x1 = c * pw, (c + 1) * pw if c < cols - 1 else w
            patch = gray[y0:y1, x0:x1]
            if patch.size < 64:
                continue
            lap_v = float(cv2.Laplacian(patch, cv2.CV_64F).var())
            conv = cv2.filter2D(patch.astype(np.float64), -1, kernel)
            noise_est = float(np.mean(np.abs(conv)))
            patch_sharpness.append(lap_v)
            patch_noise.append(noise_est)

    if not patch_noise:
        return {
            "patches_evaluated": 0,
            "noise_uniformity_cv": 0.0,
            "sharpness_dispersion_cv": 0.0,
            "spatial_consistency_score": 100.0,
        }

    mean_n = float(np.mean(patch_noise)) + 1e-6
    noise_cv = float(np.std(patch_noise)) / mean_n
    mean_s = float(np.mean(patch_sharpness)) + 1e-6
    sharp_cv = float(np.std(patch_sharpness)) / mean_s

    consistency_score = round(max(0.0, min(100.0, 100.0 - (noise_cv * 45.0))), 2)

    return {
        "patches_evaluated": len(patch_noise),
        "noise_uniformity_cv": round(noise_cv, 3),
        "sharpness_dispersion_cv": round(sharp_cv, 3),
        "spatial_consistency_score": consistency_score,
    }
