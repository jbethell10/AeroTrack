"""AeroTrack: aerial multi-object tracking and trajectory forecasting.

Usage:
  python main.py --input video.mp4 --output out.mp4
  python main.py --input video.mp4 --output out.mp4 --detector synthetic
  python main.py --input video.mp4 --output out.mp4 \
      --homography-src 100,600 1180,600 900,200 380,200 \
      --homography-dst 0,0 40,0 40,25 0,25
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

from src.detector import build_detector
from src.homography import BirdsEyeProjector
from src.predictor import predict_path
from src.tracker import Tracker
from src.visualize import draw_tracks, save_heatmap, save_trajectory_plot


def parse_points(pairs: list[str]) -> np.ndarray:
    pts = []
    for pair in pairs:
        x, y = pair.split(",")
        pts.append([float(x), float(y)])
    return np.array(pts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroTrack drone video tracker")
    p.add_argument("--input", required=True, help="input video path")
    p.add_argument("--output", required=True, help="annotated output video path")
    p.add_argument("--detector", choices=["yolo", "synthetic"], default="yolo",
                   help="'yolo' for real footage, 'synthetic' for the dev fixture")
    p.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights")
    p.add_argument("--conf", type=float, default=0.25, help="detection confidence")
    p.add_argument("--predict-frames", type=int, default=25,
                   help="trajectory forecast horizon in frames")
    p.add_argument("--homography-src", nargs=4, metavar="X,Y",
                   help="4 image points 'x,y' on the ground plane")
    p.add_argument("--homography-dst", nargs=4, metavar="X,Y",
                   help="4 matching ground-plane points 'x,y' (e.g. meters)")
    p.add_argument("--plots-dir", default=None,
                   help="directory for heatmap/trajectory plots "
                        "(default: alongside the output video)")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"error: cannot open input video {args.input!r}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    if args.detector == "yolo":
        detector = build_detector("yolo", model_path=args.model, conf=args.conf)
    else:
        detector = build_detector("synthetic")
    tracker = Tracker()

    projector = None
    if args.homography_src and args.homography_dst:
        projector = BirdsEyeProjector(parse_points(args.homography_src),
                                      parse_points(args.homography_dst))

    t0 = time.time()
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame)
        predictions = {t.id: predict_path(t, args.predict_frames) for t in tracks}

        writer.write(draw_tracks(frame, tracks, predictions))

        if frame_idx % 50 == 0 or frame_idx == total:
            print(f"frame {frame_idx}/{total or '?'}: "
                  f"{len(detections)} detections, {len(tracks)} active tracks")

    cap.release()
    writer.release()

    all_tracks = tracker.all_confirmed_tracks()
    plots_dir = args.plots_dir or os.path.dirname(os.path.abspath(args.output))
    os.makedirs(plots_dir, exist_ok=True)

    heatmap_path = os.path.join(plots_dir, "heatmap.png")
    traj_path = os.path.join(plots_dir, "trajectories.png")
    save_heatmap(all_tracks, (height, width), heatmap_path)
    save_trajectory_plot(all_tracks, (height, width), traj_path)
    if projector is not None:
        birdseye_path = os.path.join(plots_dir, "trajectories_birdseye.png")
        save_trajectory_plot(all_tracks, (height, width), birdseye_path,
                             projector=projector)
        print(f"wrote {birdseye_path}")

    elapsed = time.time() - t0
    print(f"done: {frame_idx} frames in {elapsed:.1f}s "
          f"({frame_idx / max(elapsed, 1e-9):.1f} fps), "
          f"{len(all_tracks)} confirmed tracks")
    print(f"wrote {args.output}\nwrote {heatmap_path}\nwrote {traj_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
