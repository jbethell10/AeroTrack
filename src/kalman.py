"""From-scratch constant-velocity Kalman filter for bounding-box tracking.

State (6-dim): [cx, cy, vx, vy, w, h]
  - cx, cy: box center. vx, vy: velocity in px/frame.
  - w, h: box size, modeled as static (no size velocity) — aerial objects
    change apparent size slowly, and a leaner state is more stable on the
    short, noisy tracks typical of drone footage.

Measurement (4-dim): [cx, cy, w, h] from the detector.

Plain numpy, no filterpy: predict/update are the standard KF equations.
"""

from __future__ import annotations

import numpy as np


class KalmanBoxFilter:
    def __init__(self, bbox: np.ndarray):
        # State transition: center moves by velocity each frame; size holds.
        self.F = np.eye(6)
        self.F[0, 2] = 1.0  # cx += vx
        self.F[1, 3] = 1.0  # cy += vy

        # Measurement extracts [cx, cy, w, h] from the state.
        self.H = np.zeros((4, 6))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 4] = self.H[3, 5] = 1.0

        # Noise. Velocity gets the most process noise (it is the unobserved
        # part of the state); size gets the least.
        self.Q = np.diag([1.0, 1.0, 0.5, 0.5, 0.1, 0.1])
        self.R = np.diag([1.0, 1.0, 4.0, 4.0])

        # Initial covariance: position/size fairly trusted from the first
        # detection, velocity unknown so its variance starts large.
        self.P = np.diag([10.0, 10.0, 100.0, 100.0, 10.0, 10.0])

        cx, cy, w, h = self._bbox_to_meas(bbox)
        self.x = np.array([cx, cy, 0.0, 0.0, w, h], dtype=float)

    @staticmethod
    def _bbox_to_meas(bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1])

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.bbox

    def update(self, bbox: np.ndarray) -> None:
        z = self._bbox_to_meas(bbox)
        y = z - self.H @ self.x                      # innovation
        S = self.H @ self.P @ self.H.T + self.R      # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)     # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P

    @property
    def bbox(self) -> np.ndarray:
        """Current state as [x1, y1, x2, y2]."""
        cx, cy, _, _, w, h = self.x
        w, h = max(w, 1.0), max(h, 1.0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    @property
    def center(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])
