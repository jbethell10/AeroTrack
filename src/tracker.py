"""From-scratch SORT-style multi-object tracker with appearance re-ID.

Per frame:
  1. Every live track's Kalman filter predicts its new box.
  2. Stage A — detections are matched to predicted boxes by Hungarian
     assignment (scipy.optimize.linear_sum_assignment) on an IoU cost
     matrix. IoU is the natural gate here because both sides of the match
     are boxes in the same image plane, and it is scale-aware for free.
  3. Stage B — detections still unmatched are compared (HSV color-histogram
     similarity, src/appearance.py) against recently-lost tracks; a strong
     appearance match revives the old track under its original ID instead
     of minting a new one. This is the DeepSORT insight, hand-rolled: IoU
     alone loses identity whenever overlap briefly collapses (fast camera
     motion, occlusion, a missed detection), but appearance survives the gap.
  4. Matched tracks update their filters; still-unmatched detections spawn
     new tracks; tracks unseen for max_age frames move to a lost pool where
     they stay revivable for reid_max_age frames before retiring for good.

Tracks are reported once they have min_hits consecutive matches, which
suppresses one-frame false positives from the detector.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .appearance import compute_histogram, similarity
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

    # EMA weight of the *existing* appearance model on each update. High so
    # the model adapts slowly and one bad crop (motion blur, partial
    # occlusion) cannot destroy it.
    HIST_MOMENTUM = 0.9

    def __init__(self, detection: Detection, hist: np.ndarray | None = None):
        self.id = Track._next_id
        Track._next_id += 1
        self.kf = KalmanBoxFilter(detection.bbox)
        self.class_name = detection.class_name
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.history: list[tuple[float, float]] = [self.kf.center]
        self.hist = hist  # running HSV appearance histogram (may stay None)
        self.lost_frame: int | None = None  # frame at which it entered the lost pool

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, detection: Detection, hist: np.ndarray | None = None) -> None:
        self.kf.update(detection.bbox)
        self.class_name = detection.class_name
        self.hits += 1
        self.time_since_update = 0
        self.history.append(self.kf.center)
        self._update_hist(hist)

    def revive(self, detection: Detection, hist: np.ndarray | None = None) -> None:
        """Re-identified after being lost: keep the ID, snap the filter.

        The Kalman state is stale after many missed frames, so re-init it
        on the new detection rather than trusting the drifted prediction.
        """
        self.kf = KalmanBoxFilter(detection.bbox)
        self.class_name = detection.class_name
        self.hits += 1
        self.time_since_update = 0
        self.lost_frame = None
        self.history.append(self.kf.center)
        self._update_hist(hist)

    def _update_hist(self, hist: np.ndarray | None) -> None:
        if hist is None:
            return
        if self.hist is None:
            self.hist = hist
        else:
            m = self.HIST_MOMENTUM
            self.hist = m * self.hist + (1.0 - m) * hist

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
                 min_hits: int = 3, reid_max_age: int = 50,
                 reid_similarity: float = 0.65,
                 reid_distance_frac: float = 0.5):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        # Re-ID: a lost track stays revivable for reid_max_age frames after
        # it ages out of the live set. reid_similarity gates the appearance
        # match; reid_distance_frac is a loose spatial gate (fraction of the
        # frame diagonal from the track's last known center) that stops two
        # similarly-colored subjects on opposite sides of the frame from
        # swapping IDs, while staying generous enough to absorb drift.
        self.reid_max_age = reid_max_age
        self.reid_similarity = reid_similarity
        self.reid_distance_frac = reid_distance_frac
        self.tracks: list[Track] = []
        self.lost_tracks: list[Track] = []  # confirmed tracks in the re-ID grace period
        self.frame_count = 0
        self.finished_tracks: list[Track] = []  # kept for post-run heatmap

    def update(self, detections: list[Detection],
               frame: np.ndarray | None = None) -> list[Track]:
        """Advance one frame. Returns the confirmed tracks.

        frame (BGR pixels) enables appearance re-ID; without it the tracker
        degrades gracefully to pure IoU association.
        """
        self.frame_count += 1

        det_hists = [compute_histogram(frame, d.bbox) if frame is not None
                     else None for d in detections]

        # Stage A: Hungarian on IoU between live predicted tracks and detections.
        predicted = [t.predict() for t in self.tracks]
        matches, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted)

        for det_idx, trk_idx in matches:
            self.tracks[trk_idx].update(detections[det_idx], det_hists[det_idx])

        # Stage B: try to revive recently-lost tracks by appearance before
        # spawning new IDs.
        still_unmatched = self._reidentify(
            detections, det_hists, unmatched_dets,
            frame.shape if frame is not None else None)

        for det_idx in still_unmatched:
            self.tracks.append(Track(detections[det_idx], det_hists[det_idx]))

        # Move stale tracks out of the live set. Confirmed ones enter the
        # lost pool (revivable by Stage B); unconfirmed ones just die.
        live = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                live.append(t)
            elif t.hits >= self.min_hits:
                t.lost_frame = self.frame_count
                self.lost_tracks.append(t)
        self.tracks = live

        # Expire lost tracks whose grace period is over; only then do they
        # count as finished (never both lost and finished at once).
        still_lost = []
        for t in self.lost_tracks:
            if self.frame_count - t.lost_frame <= self.reid_max_age:
                still_lost.append(t)
            else:
                self.finished_tracks.append(t)
        self.lost_tracks = still_lost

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

    def _reidentify(self, detections, det_hists, unmatched_dets, frame_shape):
        """Match unmatched detections against the lost pool by appearance.

        Greedy best-similarity-first over all (detection, lost track) pairs
        that pass the appearance threshold and the loose spatial gate.
        Returns the detection indices that remain unmatched.
        """
        if not unmatched_dets or not self.lost_tracks:
            return unmatched_dets

        max_dist = None
        if frame_shape is not None:
            diag = float(np.hypot(frame_shape[0], frame_shape[1]))
            max_dist = self.reid_distance_frac * diag

        candidates = []  # (similarity, det_idx, lost_idx)
        for d in unmatched_dets:
            if det_hists[d] is None:
                continue
            det_cx = (detections[d].bbox[0] + detections[d].bbox[2]) / 2.0
            det_cy = (detections[d].bbox[1] + detections[d].bbox[3]) / 2.0
            for li, lost in enumerate(self.lost_tracks):
                if lost.hist is None:
                    continue
                if max_dist is not None:
                    lx, ly = lost.center
                    if np.hypot(det_cx - lx, det_cy - ly) > max_dist:
                        continue
                sim = similarity(lost.hist, det_hists[d])
                if sim >= self.reid_similarity:
                    candidates.append((sim, d, li))

        candidates.sort(reverse=True)
        used_dets, used_lost = set(), set()
        for sim, d, li in candidates:
            if d in used_dets or li in used_lost:
                continue
            track = self.lost_tracks[li]
            track.revive(detections[d], det_hists[d])
            self.tracks.append(track)
            used_dets.add(d)
            used_lost.add(li)

        self.lost_tracks = [t for i, t in enumerate(self.lost_tracks)
                            if i not in used_lost]
        return [d for d in unmatched_dets if d not in used_dets]

    def all_confirmed_tracks(self) -> list[Track]:
        """Every track (live, lost-but-revivable, or finished) ever confirmed."""
        return (self.finished_tracks + self.lost_tracks +
                [t for t in self.tracks if t.hits >= self.min_hits])
