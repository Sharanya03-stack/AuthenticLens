"""Generate sample HIGH, MEDIUM, and LOW quality images and videos for local testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


OUT_DIR = Path(__file__).resolve().parent.parent / "sample_media"


def make_scene(width: int, height: int, offset: int = 0) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    step = max(16, width // 36)
    for y in range(0, height, step):
        for x in range(0, width, step):
            val = (210, 220, 232) if ((x // step + y // step) % 2 == 0) else (32, 42, 68)
            img[y : y + step, x : x + step] = val
    cx = int(width * 0.5) + offset
    cy = int(height * 0.5)
    r = max(18, min(width, height) // 5)
    cv2.circle(img, (cx, cy), r, (190, 130, 240), -1)
    cv2.circle(img, (cx, cy), r, (240, 240, 255), 3)
    cv2.rectangle(img, (width // 10, height // 10), (width - width // 10, height - height // 10), (70, 190, 230), 3)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. HIGH QUALITY image (1280x720 PNG, crisp edges)
    hq = make_scene(1280, 720)
    cv2.imwrite(str(OUT_DIR / "sample_high_quality.png"), hq)

    # 2. MEDIUM QUALITY image (854x480 JPEG, mild blur + moderate compression)
    mq = cv2.GaussianBlur(make_scene(854, 480), (5, 5), 1.4)
    cv2.imwrite(str(OUT_DIR / "sample_medium_quality.jpg"), mq, [int(cv2.IMWRITE_JPEG_QUALITY), 68])

    # 3. LOW QUALITY image (280x200 JPEG, strong blur + heavy compression)
    lq = cv2.GaussianBlur(make_scene(280, 200), (17, 17), 6.0)
    cv2.imwrite(str(OUT_DIR / "sample_low_quality.jpg"), lq, [int(cv2.IMWRITE_JPEG_QUALITY), 25])

    # 4. LOW QUALITY video (320x240 MP4 with motion for temporal & optical-flow routing)
    vid_path = OUT_DIR / "sample_low_quality_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (320, 240))
    for i in range(30):
        frame = cv2.GaussianBlur(make_scene(320, 240, offset=(i - 15) * 4), (11, 11), 4.0)
        writer.write(frame)
    writer.release()

    # 5. HIGH QUALITY video (1280x720 MP4, sharp motion)
    hq_vid_path = OUT_DIR / "sample_high_quality_video.mp4"
    writer_hq = cv2.VideoWriter(str(hq_vid_path), fourcc, 15.0, (1280, 720))
    for i in range(24):
        frame = make_scene(1280, 720, offset=(i - 12) * 12)
        writer_hq.write(frame)
    writer_hq.release()

    print(f"Generated sample media files in {OUT_DIR}:")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
