"""Per-frame object detection.

Two interchangeable detectors behind the same interface:

- YoloDetector: pretrained YOLOv8 (ultralytics) for real drone footage.
- SyntheticDetector: brightness-threshold blob detector for the synthetic
  dev fixture (YOLO has never seen "white circle on gray", so the fixture
  needs its own detector to exercise the rest of the pipeline).

Both expose detect(frame) -> list[Detection], so the tracker never knows
which one is upstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] in pixels
    class_name: str
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)


class YoloDetector:
    """Pretrained YOLOv8 wrapper. Detection is the one off-the-shelf stage
    of this pipeline; everything downstream is hand-rolled."""

    # COCO classes relevant to aerial campus footage (Stanford Drone Dataset
    # categories: pedestrians, cyclists, cars, buses, carts).
    DEFAULT_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.25,
                 classes: set[str] | None = None):
        from ultralytics import YOLO  # lazy: keeps synthetic runs torch-free

        self.model = YOLO(model_path)
        self.conf = conf
        self.classes = classes if classes is not None else self.DEFAULT_CLASSES

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            name = results.names[int(box.cls)]
            if self.classes and name not in self.classes:
                continue
            detections.append(Detection(
                bbox=box.xyxy[0].cpu().numpy().astype(float),
                class_name=name,
                confidence=float(box.conf),
            ))
        return detections


class SyntheticDetector:
    """Detects bright moving shapes on the dark background produced by
    tools/make_synthetic_video.py. Dev fixture only."""

    def __init__(self, threshold: int = 100, min_area: int = 60):
        self.threshold = threshold
        self.min_area = min_area

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        detections = []
        for i in range(1, n):  # label 0 is background
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            detections.append(Detection(
                bbox=np.array([x, y, x + w, y + h], dtype=float),
                class_name="object",
                confidence=1.0,
            ))
        return detections


def build_detector(kind: str, **kwargs):
    if kind == "yolo":
        return YoloDetector(**kwargs)
    if kind == "synthetic":
        return SyntheticDetector()
    raise ValueError(f"unknown detector: {kind!r} (expected 'yolo' or 'synthetic')")
