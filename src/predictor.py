"""Short-horizon trajectory prediction.

Constant-velocity extrapolation driven directly by the Kalman filter's
velocity estimate: the filter has already smoothed position and velocity
over the track's history, so rolling the same motion model forward N frames
is the honest forecast of "where is this heading if nothing changes".
"""

from __future__ import annotations

from .tracker import Track


def predict_path(track: Track, n_frames: int) -> list[tuple[float, float]]:
    """Future centers for the next n_frames, one point per frame."""
    cx, cy = track.center
    vx, vy = track.velocity
    return [(cx + vx * k, cy + vy * k) for k in range(1, n_frames + 1)]
