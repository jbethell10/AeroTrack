"""Overlay rendering and offline plots.

Per-frame overlays (OpenCV): bounding box, ID label, fading trail of past
centers, dotted predicted path. Track color is assigned from a fixed
colorblind-safe palette (Okabe-Ito) keyed to the track ID, so a track keeps
its color for its whole life and colors are never reshuffled as tracks
appear or die.

Offline plots (matplotlib): a position-density heatmap (sequential
perceptually-uniform colormap) and a trajectory line plot, optionally in
bird's-eye ground coordinates.
"""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tracker import Track

# Okabe-Ito categorical palette as BGR for OpenCV, fixed order.
_PALETTE_BGR = [
    (0, 159, 230),    # orange
    (233, 180, 86),   # sky blue
    (115, 158, 0),    # bluish green
    (178, 114, 0),    # blue
    (0, 94, 213),     # vermillion
    (167, 121, 204),  # reddish purple
    (66, 228, 240),   # yellow
    (153, 153, 153),  # gray
]


def track_color(track_id: int) -> tuple[int, int, int]:
    return _PALETTE_BGR[(track_id - 1) % len(_PALETTE_BGR)]


def draw_tracks(frame: np.ndarray, tracks: list[Track],
                predictions: dict[int, list[tuple[float, float]]],
                trail_length: int = 30) -> np.ndarray:
    out = frame.copy()
    for track in tracks:
        color = track_color(track.id)
        x1, y1, x2, y2 = track.bbox.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"#{track.id} {track.class_name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Fading trail: older segments blend further into the frame.
        trail = track.history[-trail_length:]
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            p0 = tuple(np.array(trail[i - 1], dtype=int))
            p1 = tuple(np.array(trail[i], dtype=int))
            faded = tuple(int(c * alpha) for c in color)
            cv2.line(out, p0, p1, faded, 2, cv2.LINE_AA)

        # Predicted path as dots, spaced one per future frame.
        for px, py in predictions.get(track.id, []):
            cv2.circle(out, (int(px), int(py)), 2, color, -1, cv2.LINE_AA)

    return out


def save_heatmap(tracks: list[Track], frame_shape: tuple[int, int],
                 path: str, bins: int = 80) -> None:
    """Position-density heatmap of all confirmed track centers."""
    h, w = frame_shape[:2]
    points = [p for t in tracks for p in t.history]

    fig, ax = plt.subplots(figsize=(8, 8 * h / w))
    if points:
        pts = np.array(points)
        hist, _, _ = np.histogram2d(
            pts[:, 0], pts[:, 1],
            bins=[bins, max(int(bins * h / w), 10)],
            range=[[0, w], [0, h]])
        ax.imshow(hist.T, extent=[0, w, h, 0], cmap="magma",
                  interpolation="bilinear", aspect="equal")
    ax.set_title("Track position density")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_trajectory_plot(tracks: list[Track], frame_shape: tuple[int, int],
                         path: str, projector=None) -> None:
    """Trajectory lines per track; ground-plane coordinates if a
    BirdsEyeProjector is supplied, otherwise image coordinates."""
    h, w = frame_shape[:2]
    fig, ax = plt.subplots(figsize=(8, 8 * h / w))

    for track in tracks:
        pts = track.history
        if projector is not None:
            pts = projector.project(pts)
        pts = np.asarray(pts)
        if len(pts) < 2:
            continue
        b, g, r = track_color(track.id)
        ax.plot(pts[:, 0], pts[:, 1], color=(r / 255, g / 255, b / 255),
                linewidth=1.5, label=f"#{track.id}")
        ax.plot(pts[-1, 0], pts[-1, 1], "o", markersize=4,
                color=(r / 255, g / 255, b / 255))

    if projector is None:
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)  # image coordinates: y grows downward
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.set_title("Track trajectories (image plane)")
    else:
        ax.set_xlabel("ground X")
        ax.set_ylabel("ground Y")
        ax.set_title("Track trajectories (bird's-eye)")
        ax.set_aspect("equal")
    ax.grid(True, linewidth=0.4, alpha=0.4)
    if 0 < len(tracks) <= 8:
        ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
