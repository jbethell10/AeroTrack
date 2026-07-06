"""From-scratch SORT-style multi-object tracker.

Per frame:
  1. Every live track's Kalman filter predicts its new box.
  2. Detections are matched to predicted boxes by Hungarian assignment
     (scipy.optimize.linear_sum_assignment) on an IoU cost matrix — IoU is
     the natural gate here because both sides of the match are boxes in the
     same image plane, and it is scale-aware for free.
  3. Matched tracks update their filters; unmatched detections spawn new
     tracks; tracks unseen for max_age frames are killed.

Tracks are reported once they have min_hits consecutive matches, which
suppresses one-frame false positives from the detector.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection
from .kalman import KalmanBoxFilter


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


class Track:
    _next_id = 1

    def __init__(self, detection: Detection):
        self.id = Track._next_id
        Track._next_id += 1
        self.kf = KalmanBoxFilter(detection.bbox)
        self.class_name = detection.class_name
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.history: list[tuple[float, float]] = [self.kf.center]

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, detection: Detection) -> None:
        self.kf.update(detection.bbox)
        self.class_name = detection.class_name
        self.hits += 1
        self.time_since_update = 0
        self.history.append(self.kf.center)

    @property
    def bbox(self) -> np.ndarray:
        return self.kf.bbox

    @property
    def center(self) -> tuple[float, float]:
        return self.kf.center

    @property
    def velocity(self) -> tuple[float, float]:
        return self.kf.velocity


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 15,
                 min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self.frame_count = 0
        self.finished_tracks: list[Track] = []  # kept for post-run heatmap

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance one frame. Returns the confirmed tracks."""
        self.frame_count += 1

        predicted = [t.predict() for t in self.tracks]
        matches, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted)

        for det_idx, trk_idx in matches:
            self.tracks[trk_idx].update(detections[det_idx])
        for det_idx in unmatched_dets:
            self.tracks.append(Track(detections[det_idx]))

        # Retire stale tracks, keeping confirmed ones for offline plots.
        live = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                live.append(t)
            elif t.hits >= self.min_hits:
                self.finished_tracks.append(t)
        self.tracks = live

        return [t for t in self.tracks
                if t.time_since_update == 0
                and (t.hits >= self.min_hits or self.frame_count <= self.min_hits)]

    def _associate(self, detections, predicted_boxes):
        if not detections or not predicted_boxes:
            return [], list(range(len(detections))), list(range(len(predicted_boxes)))

        iou_matrix = np.zeros((len(detections), len(predicted_boxes)))
        for d, det in enumerate(detections):
            for t, box in enumerate(predicted_boxes):
                iou_matrix[d, t] = iou(det.bbox, box)

        # Hungarian on negated IoU = maximize total overlap.
        det_idx, trk_idx = linear_sum_assignment(-iou_matrix)

        matches, matched_d, matched_t = [], set(), set()
        for d, t in zip(det_idx, trk_idx):
            if iou_matrix[d, t] >= self.iou_threshold:
                matches.append((d, t))
                matched_d.add(d)
                matched_t.add(t)

        unmatched_dets = [d for d in range(len(detections)) if d not in matched_d]
        unmatched_trks = [t for t in range(len(predicted_boxes)) if t not in matched_t]
        return matches, unmatched_dets, unmatched_trks

    def all_confirmed_tracks(self) -> list[Track]:
        """Every track (live or finished) that was ever confirmed."""
        return self.finished_tracks + [
            t for t in self.tracks if t.hits >= self.min_hits]
