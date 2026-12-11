"""Media preprocessing and representative video frame extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

from app.config import QUALITY_THRESHOLDS
from app.utils.media_utils import detect_video_audio_track


@dataclass
class ExtractedFrame:
    frame_index: int
    timestamp_seconds: float
    image_bgr: np.ndarray


@dataclass
class PreprocessedImage:
    image_bgr: np.ndarray
    width: int
    height: int
    file_size_bytes: int


@dataclass
class PreprocessedVideo:
    frames: List[ExtractedFrame]
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    file_size_bytes: int
    has_audio_track: bool


def preprocess_image(file_path: Path, file_size_bytes: int) -> PreprocessedImage:
    """Load an image reliably as BGR numpy array using Pillow -> OpenCV conversion."""
    with Image.open(file_path) as pil_img:
        rgb = pil_img.convert("RGB")
        arr_rgb = np.array(rgb, dtype=np.uint8)
    image_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    height, width = image_bgr.shape[:2]
    return PreprocessedImage(
        image_bgr=image_bgr,
        width=int(width),
        height=int(height),
        file_size_bytes=file_size_bytes,
    )


def preprocess_video(
    file_path: Path,
    file_size_bytes: int,
    max_frames: int = QUALITY_THRESHOLDS.video_max_sampled_frames,
) -> PreprocessedVideo:
    """Uniformly sample representative frames across a video using OpenCV."""
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError("Unable to open video for preprocessing.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 24.0
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        frames: List[ExtractedFrame] = []

        if reported_frames > 0:
            target_count = min(max_frames, max(1, reported_frames))
            indices = np.linspace(0, max(0, reported_frames - 1), num=target_count, dtype=int)
            unique_indices = sorted(set(int(i) for i in indices))

            for idx in unique_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(
                        ExtractedFrame(
                            frame_index=idx,
                            timestamp_seconds=round(idx / fps, 3),
                            image_bgr=frame,
                        )
                    )

        # Fallback sequential read if seeking failed or frame count wasn't in container header
        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_seq: List[tuple[int, np.ndarray]] = []
            idx = 0
            while idx < 300:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_seq.append((idx, frame))
                idx += 1
            if not all_seq:
                raise ValueError("No decodable frames found in video.")
            reported_frames = len(all_seq)
            sample_positions = np.linspace(
                0, len(all_seq) - 1, num=min(max_frames, len(all_seq)), dtype=int
            )
            for pos in sorted(set(int(p) for p in sample_positions)):
                f_idx, f_img = all_seq[pos]
                frames.append(
                    ExtractedFrame(
                        frame_index=f_idx,
                        timestamp_seconds=round(f_idx / fps, 3),
                        image_bgr=f_img,
                    )
                )

        height, width = frames[0].image_bgr.shape[:2]
        total_frames = max(reported_frames, len(frames))
        duration_seconds = round(total_frames / fps, 2) if fps > 0 else 0.0
        has_audio = detect_video_audio_track(file_path)

        return PreprocessedVideo(
            frames=frames,
            width=int(width),
            height=int(height),
            fps=round(fps, 2),
            total_frames=total_frames,
            duration_seconds=duration_seconds,
            file_size_bytes=file_size_bytes,
            has_audio_track=has_audio,
        )
    finally:
        cap.release()
