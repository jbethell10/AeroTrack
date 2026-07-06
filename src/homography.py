"""Hand-rolled planar homography (DLT) for bird's-eye projection.

Given >= 4 correspondences between image points and ground-plane points,
estimate the 3x3 homography H with the Direct Linear Transform:

  Each correspondence (x, y) -> (X, Y) contributes two rows of A·h = 0;
  h is the right singular vector of A with the smallest singular value.

Points are Hartley-normalized (centroid at origin, mean distance sqrt(2))
before building A — without this the SVD is badly conditioned for
pixel-scale coordinates. Same DLT machinery as the essential-matrix
estimation in the sibling photogrammetry project, one dimension down.
"""

from __future__ import annotations

import numpy as np


def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized points, 3x3 similarity transform T)."""
    centroid = pts.mean(axis=0)
    dists = np.linalg.norm(pts - centroid, axis=1)
    scale = np.sqrt(2.0) / max(dists.mean(), 1e-12)
    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ])
    homog = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ homog.T).T[:, :2], T


def compute_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """DLT homography mapping src (image) points to dst (ground) points."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape[0] < 4 or src.shape != dst.shape:
        raise ValueError("need >= 4 matching point pairs")

    src_n, T_src = _normalize(src)
    dst_n, T_dst = _normalize(dst)

    A = []
    for (x, y), (X, Y) in zip(src_n, dst_n):
        A.append([-x, -y, -1, 0, 0, 0, X * x, X * y, X])
        A.append([0, 0, 0, -x, -y, -1, Y * x, Y * y, Y])
    _, _, Vt = np.linalg.svd(np.array(A))
    H_n = Vt[-1].reshape(3, 3)

    # Undo the normalization: H = T_dst^-1 · H_n · T_src
    H = np.linalg.inv(T_dst) @ H_n @ T_src
    return H / H[2, 2]


class BirdsEyeProjector:
    def __init__(self, image_points: np.ndarray, ground_points: np.ndarray):
        self.H = compute_homography(image_points, ground_points)

    def project(self, points: list[tuple[float, float]]) -> np.ndarray:
        """Project image points to the ground plane. Returns (N, 2)."""
        if not points:
            return np.empty((0, 2))
        pts = np.hstack([np.asarray(points, dtype=float),
                         np.ones((len(points), 1))])
        mapped = (self.H @ pts.T).T
        return mapped[:, :2] / mapped[:, 2:3]
