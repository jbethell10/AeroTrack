"""Dev fixture: renders a short video of bright shapes moving on known
trajectories so the pipeline can be exercised end-to-end without real
drone footage. Pair with `--detector synthetic`.

Usage: python tools/make_synthetic_video.py [output.mp4]
"""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np

WIDTH, HEIGHT, FPS, FRAMES = 640, 480, 30, 240


def positions(t: float) -> list[tuple[float, float, str]]:
    """(x, y, shape) for each actor at frame t. Linear walkers plus one
    circular 'cyclist' so tracks cross and the association gets exercised."""
    return [
        (60 + 2.1 * t, 120 + 0.9 * t, "circle"),
        (WIDTH - 60 - 2.4 * t, 90 + 1.3 * t, "square"),
        (80 + 1.6 * t, HEIGHT - 80 - 1.1 * t, "circle"),
        (WIDTH / 2 + 130 * math.cos(t * 0.045),
         HEIGHT / 2 + 100 * math.sin(t * 0.045), "square"),
    ]


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "synthetic.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WIDTH, HEIGHT))
    for t in range(FRAMES):
        frame = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
        for x, y, shape in positions(float(t)):
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                continue
            if shape == "circle":
                cv2.circle(frame, (int(x), int(y)), 14, (230, 230, 230), -1)
            else:
                cv2.rectangle(frame, (int(x) - 13, int(y) - 13),
                              (int(x) + 13, int(y) + 13), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    print(f"wrote {out_path} ({FRAMES} frames, {WIDTH}x{HEIGHT} @ {FPS}fps)")


if __name__ == "__main__":
    main()
