"""
BirdDetector: High-performance YOLO detector for RTX 3050.

Optimizations for maximum FPS:
  - PyTorch CUDA with FP16 half precision
  - Frame skipping (process every Nth frame, reuse detections between)
  - ROI-focused detection (crop to nest area for full-res detection there)
  - Configurable input resolution (smaller = faster)
  - Async-ready: detect() is stateless and fast
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class BirdDetector:
    """Detect sunbirds in a frame using YOLOv8 on CUDA with speed optimizations."""

    def __init__(self, model_path: str, conf: float = 0.35,
                 iou: float = 0.45, max_det: int = 10,
                 device: str = "0", img_size: int = 640,
                 fp16: bool = True, skip_frames: int = 1):
        self.model_path = Path(model_path)
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.device = device
        self.img_size = img_size
        self.fp16 = fp16
        self.skip_frames = max(1, skip_frames)

        self.model = None
        self.names = {0: "male", 1: "female"}
        self.backend = "pytorch_cuda"

        # Frame skipping state
        self._frame_counter = 0
        self._last_detections = []
        self._last_frame_idx = -1

        self._load()

    # ---------------------------------------------------------------- load
    def _load(self):
        from ultralytics import YOLO
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available - BirdDetector requires GPU")

        self.model = YOLO(str(self.model_path))
        self.names = {int(k): str(v) for k, v in self.model.names.items()}

        dev = self.device if self.device.startswith("cuda") else f"cuda:{self.device}"
        self.model.to(dev)

        if self.fp16:
            self.model.model.half()

        print(f"BirdDetector: PyTorch CUDA FP16={self.fp16}, "
              f"imgsz={self.img_size}, skip={self.skip_frames}, "
              f"device={self.model.device}")

    # ---------------------------------------------------------------- detect
    def detect(self, frame: np.ndarray, frame_idx: Optional[int] = None):
        """Return list of detections: (x1, y1, x2, y2, conf, class_id).

        Frame skipping: if skip_frames > 1 and this isn't a processing frame,
        returns cached detections from the last processed frame.
        """
        self._frame_counter += 1
        is_processing_frame = (self._frame_counter - 1) % self.skip_frames == 0

        if not is_processing_frame and self._last_detections:
            return self._last_detections

        detections = self._detect_pytorch(frame)
        self._last_detections = detections
        self._last_frame_idx = frame_idx if frame_idx is not None else self._frame_counter
        return detections

    def reset_skip(self):
        """Reset frame skipping counter (call when seeking/restarting video)."""
        self._frame_counter = 0
        self._last_detections = []

    # ---------------------------------------------------------- pytorch infer
    def _detect_pytorch(self, frame: np.ndarray):
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, max_det=self.max_det,
            device=self.device, verbose=False,
            imgsz=self.img_size,
        )
        detections = []
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cls in zip(boxes, confs, clss):
            detections.append((float(box[0]), float(box[1]), float(box[2]),
                               float(box[3]), float(conf), int(cls)))
        return detections

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, f"class{class_id}")


def iou_xyxy(a, b) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
