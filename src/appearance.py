"""Hand-rolled appearance descriptor for track re-identification.

The descriptor is a coarse HSV color histogram (Hue x Saturation, 16x16
bins) of the detection crop. Hue/Saturation are used instead of RGB because
they are less sensitive to brightness changes between frames, and coarse
bins keep the descriptor tolerant to small crop misalignments. No learned
embedding network — this stays in the same from-scratch spirit as the
tracker, and a color histogram is a legitimate, explainable re-ID cue.

Similarity is histogram correlation (cv2.HISTCMP_CORREL): 1.0 for identical
distributions, ~0 for unrelated ones.
"""

from __future__ import annotations

import cv2
import numpy as np

# Coarse Hue x Saturation binning: robust to noise and slight misalignment.
_H_BINS = 16
_S_BINS = 16


def compute_histogram(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
    """HSV (H, S) histogram of the bbox crop, L1-normalized.

    Returns None when the box has no valid overlap with the frame
    (degenerate detection at the image border).
    """
    h, w = frame.shape[:2]
    x1 = int(max(0, min(bbox[0], w - 1)))
    y1 = int(max(0, min(bbox[1], h - 1)))
    x2 = int(max(0, min(bbox[2], w)))
    y2 = int(max(0, min(bbox[3], h)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [_H_BINS, _S_BINS],
                        [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Histogram correlation in [-1, 1]; higher = more similar."""
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
