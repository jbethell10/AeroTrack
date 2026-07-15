# AeroTrack

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tracker](https://img.shields.io/badge/tracker-built%20from%20scratch-orange)

**Aerial multi-object tracking and short-horizon trajectory forecasting for drone video — with the tracker built from scratch.**

Drone video goes in; out comes an annotated video where every pedestrian, cyclist, and vehicle carries a persistent ID, a fading trail of where it has been, and a dotted forecast of where it is headed — plus a bird's-eye projection of every trajectory onto the ground plane and a heatmap of where movement concentrates.

This is the problem domain of the [Stanford Drone Dataset](https://cvgl.stanford.edu/projects/uav_data/): aerial campus footage of people, bikes, and cars, used for multi-object tracking and trajectory prediction research. AeroTrack is a compact, working implementation of that whole loop.

## Screenshots

| Tracked frame (boxes, IDs, trails) | Trajectory plot (real footage) | Position heatmap (real footage) |
|---|---|---|
| ![Annotated frame with tracked boxes and IDs](docs/images/frame120.png) | ![Per-track trajectory plot from real footage](docs/images/trajectories_real.png) | ![Position density heatmap from real footage](docs/images/heatmap_real.png) |

A per-track thumbnail crop pulled from the re-ID pipeline:

<img src="docs/images/track_thumbnail.jpg" alt="Cropped thumbnail of a single tracked subject" width="240">

## Why this project

AeroTrack is the sibling of my drone photogrammetry pipeline (SIFT matching → Essential Matrix → triangulation → Poisson meshing, all hand-rolled). Same philosophy, different problem: **build the core algorithm yourself instead of importing a package that does the whole job.**

What that means concretely:

| Stage | Built from scratch? |
|---|---|
| Object detection | **No — deliberately.** Pretrained YOLOv8 (`ultralytics`). Detection is a solved commodity; retraining it teaches nothing and burns the time budget. |
| Multi-object tracking | **Yes.** A SORT-style tracker written from the equations up: my own constant-velocity Kalman filter (plain numpy — no `filterpy`) and Hungarian assignment on an IoU cost matrix (`scipy.optimize.linear_sum_assignment` for the LP solve). |
| Trajectory forecasting | **Yes.** Constant-velocity extrapolation driven by the Kalman filter's smoothed velocity state, rolled forward N frames. |
| Bird's-eye homography | **Yes.** Hand-rolled DLT with Hartley normalization — the same SVD machinery as the essential-matrix step in the photogrammetry project, one dimension down. |
| Visualization | OpenCV overlays + matplotlib plots. |

## Architecture

```
video frame
   │
   ▼
Detector (src/detector.py) ── pretrained YOLOv8; swappable interface,
   │                          detect(frame) -> [Detection(bbox, class, conf)]
   ▼
Tracker (src/tracker.py) ──── SORT-style association loop:
   │                          1. each track's Kalman filter (src/kalman.py,
   │                             state [cx, cy, vx, vy, w, h]) predicts its box
   │                          2. Hungarian matching, IoU cost, gated at 0.3
   │                          3. unmatched det → appearance re-ID against
   │                             recently-lost tracks (src/appearance.py)
   │                             before spawning a new ID
   │                          4. matched → KF update; unseen for 15 frames →
   │                             lost pool (revivable ~50 frames) → retired
   ▼
Predictor (src/predictor.py) ─ constant-velocity forecast, N frames ahead
   │
   ├──▶ Visualizer (src/visualize.py) ─ boxes, IDs, fading trails, predicted
   │                                    paths → output video; heatmap +
   │                                    trajectory plots → PNGs
   └──▶ Homography (src/homography.py) ─ optional DLT projection of every
                                         trajectory onto the ground plane
```

## Re-identification

Base SORT is IoU-only: the moment a subject's predicted box stops overlapping its next detection (fast camera pan, brief occlusion, a missed detection frame), the track ages out and the subject comes back as a *new* ID. AeroTrack closes that gap with a hand-rolled appearance cue — the same insight as DeepSORT, without the pretrained embedding network:

- Each track keeps a running **HSV color histogram** (Hue×Saturation, 16×16 bins) of its detection crops, updated by exponential moving average so one blurry crop can't corrupt it (`src/appearance.py`).
- Tracks that age out of the live set move to a **lost pool** for ~50 frames instead of being discarded.
- Any detection unmatched by IoU is compared against the lost pool (histogram correlation, gated at 0.65, plus a loose spatial gate of half the frame diagonal). A match **revives the old track under its original ID**, snapping its Kalman filter to the new detection.

Known limits, stated plainly: a color histogram is not a learned embedding — two similarly-dressed subjects can still be confused, and a drastic lighting change between loss and re-detection defeats it. It is, however, fully explainable and keeps the tracker dependency-free.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start (no drone required)

A synthetic fixture generates a test video with known trajectories, so the full pipeline runs end-to-end out of the box:

```bash
python tools/make_synthetic_video.py synthetic.mp4
python main.py --input synthetic.mp4 --output output/annotated.mp4 --detector synthetic
```

Outputs: `output/annotated.mp4` (boxes, IDs, trails, forecasts), `output/heatmap.png` (position density), `output/trajectories.png` (per-track paths).

`--detector synthetic` is a simple blob detector for the fixture's shapes; everything downstream (tracking, prediction, plots) is identical to a real run.

## Real-footage smoke test

The YOLO path has been validated end-to-end on a real (non-drone) phone clip kept locally in `test_footage/` (gitignored — a temporary stand-in used purely to exercise the detection→tracking→prediction path, **not** final submission footage):

```bash
python main.py --input test_footage/IMG_5212.MOV --output output/real_test/tracked.mp4 \
    --plots-dir output/real_test
```

Result: 595 frames at ~27 fps on CPU (yolov8n), 9 confirmed tracks, sensible boxes/IDs/trails/forecasts and coherent trajectory plots. Ground-level handheld footage violates the stationary-camera assumption, so image-plane trajectories partly reflect camera motion — fine for a code-path check; swap in real drone footage for meaningful results.

## Running on real drone footage

1. Record video from a hover or slow, high-altitude pass (the tracker assumes the camera is roughly stationary per short window; a gimbal-stabilized hover is ideal).
2. Run with the default YOLO detector — weights auto-download on first use:

```bash
python main.py --input my_flight.mp4 --output output/annotated.mp4
```

Useful flags:

- `--model yolov8s.pt` — a larger model if small/high-altitude objects are missed (`yolov8n.pt` is the fast default).
- `--conf 0.15` — lower the confidence threshold for high-altitude footage where objects are small.
- `--predict-frames 40` — longer forecast horizon.

### Bird's-eye view

Pick 4 pixel locations in your footage that lie on the ground plane (e.g. corners of a plaza or crosswalk markings) and measure their real-world layout in meters:

```bash
python main.py --input my_flight.mp4 --output output/annotated.mp4 \
    --homography-src 100,600 1180,600 900,200 380,200 \
    --homography-dst 0,0 40,0 40,25 0,25
```

This adds `output/trajectories_birdseye.png`: every trajectory in metric ground coordinates — real-world speeds and paths, not pixels.

## Honest limitations

- The forecaster is constant-velocity: excellent for the few-second horizons it targets, blind to intent (it will not predict a turn). A learned predictor (e.g. Social-LSTM, as benchmarked on the Stanford Drone Dataset) is the natural next step and slots in behind `predict_path()`.
- The re-ID descriptor is a color histogram, not a learned embedding: it can still confuse two similarly-colored/dressed subjects, and it will not re-identify across a drastic lighting change. Two objects overlapping heavily can also still swap IDs within Stage A.
- The homography assumes a flat ground plane and stationary camera.
