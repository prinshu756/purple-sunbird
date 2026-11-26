"""
OcrTimestampReader: reads burned-in HH:MM:SS timestamps from video frames
using RapidOCR (ONNX Runtime with CUDA/TensorRT providers).

Replaces the manual --timestamp-offset: the actual wall-clock time is read
from the footage itself via OCR, so detection events are logged with real
timestamps.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
    _RAPIDOCR_AVAILABLE = True
except ImportError:
    _RAPIDOCR_AVAILABLE = False

_TIMESTAMP_RE = re.compile(r'(\d{1,2}):(\d{2}):(\d{2})')


@dataclass
class OcrTimestamp:
    """A single OCR timestamp read from a frame."""
    frame_idx: int
    video_seconds: float       # frame_idx / fps
    clock_hms: str             # raw HH:MM:SS string from OCR
    clock_seconds: float       # HH:MM:SS converted to seconds
    conf: float                # OCR confidence for the timestamp text
    ok: bool                   # True if a valid timestamp was found


class OcrTimestampReader:
    """Reads burned-in timestamps from video frames via OCR.

    Uses RapidOCR which runs on GPU via ONNX Runtime CUDA/TensorRT EP.
    Reads every N frames and interpolates between reads.
    """

    def __init__(self, video_fps: float, read_every_n_frames: int = 25,
                 conf_threshold: float = 0.5, max_drift_seconds: float = 2.0,
                 enabled: bool = True):
        self.video_fps = video_fps
        self.read_every_n_frames = max(1, read_every_n_frames)
        self.conf_threshold = conf_threshold
        self.max_drift_seconds = max_drift_seconds
        self.enabled = enabled

        self._ocr = None
        self._last_good: Optional[OcrTimestamp] = None
        self._read_count = 0

        if enabled and not _RAPIDOCR_AVAILABLE:
            print("OCR timestamp: rapidocr-onnxruntime not installed, "
                  "falling back to frame-index timestamps.")
            self.enabled = False

    def _ensure_ocr(self) -> bool:
        if not self.enabled or self._ocr is not None:
            return self.enabled and self._ocr is not None
        if not _RAPIDOCR_AVAILABLE:
            return False
        try:
            self._ocr = RapidOCR()
            print("OCR timestamp: RapidOCR ready (GPU via ONNX Runtime).")
            return True
        except Exception as exc:
            print(f"OCR timestamp: failed to init RapidOCR: {exc}")
            self.enabled = False
            return False

    def read(self, frame: np.ndarray, frame_idx: int) -> OcrTimestamp:
        """Attempt to read a timestamp from one frame.

        Only runs OCR every read_every_n_frames frames; otherwise interpolates
        from the last good read.
        """
        video_seconds = frame_idx / self.video_fps if self.video_fps else 0.0

        if not self.enabled or not self._ensure_ocr():
            return OcrTimestamp(
                frame_idx=frame_idx, video_seconds=video_seconds,
                clock_hms="", clock_seconds=video_seconds, conf=0.0, ok=False)

        # Only OCR every N frames to save GPU time.
        # If no timestamp has ever been found, still try on the interval.
        if frame_idx % self.read_every_n_frames != 0:
            if self._last_good is not None:
                # Interpolate from last good read
                dt = video_seconds - self._last_good.video_seconds
                est_clock = self._last_good.clock_seconds + dt
                return OcrTimestamp(
                    frame_idx=frame_idx, video_seconds=video_seconds,
                    clock_hms=self._last_good.clock_hms,
                    clock_seconds=est_clock, conf=self._last_good.conf * 0.5,
                    ok=True)
            # No last_good yet: skip this frame, try again on next interval
            return OcrTimestamp(
                frame_idx=frame_idx, video_seconds=video_seconds,
                clock_hms="", clock_seconds=video_seconds, conf=0.0, ok=False)

        try:
            result, _ = self._ocr(frame)
        except Exception:
            result = None

        best: Optional[OcrTimestamp] = None
        if result:
            for box, text, conf in result:
                if conf < self.conf_threshold:
                    continue
                m = _TIMESTAMP_RE.search(str(text))
                if m:
                    h, m_, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    clock_s = h * 3600 + m_ * 60 + s
                    # Sanity check: don't accept wildly drifting timestamps
                    if self._last_good is not None:
                        drift = abs(clock_s - (self._last_good.clock_seconds +
                                               (video_seconds - self._last_good.video_seconds)))
                        if drift > self.max_drift_seconds:
                            continue
                    best = OcrTimestamp(
                        frame_idx=frame_idx, video_seconds=video_seconds,
                        clock_hms=m.group(0), clock_seconds=float(clock_s),
                        conf=float(conf), ok=True)
                    break  # take first valid timestamp

        if best is not None:
            self._last_good = best
            self._read_count += 1
            return best

        # Fallback: interpolate from last good or use video_seconds
        if self._last_good is not None:
            dt = video_seconds - self._last_good.video_seconds
            est_clock = self._last_good.clock_seconds + dt
            return OcrTimestamp(
                frame_idx=frame_idx, video_seconds=video_seconds,
                clock_hms=self._last_good.clock_hms,
                clock_seconds=est_clock, conf=self._last_good.conf * 0.5,
                ok=True)

        return OcrTimestamp(
            frame_idx=frame_idx, video_seconds=video_seconds,
            clock_hms="", clock_seconds=video_seconds, conf=0.0, ok=False)

    def close(self) -> None:
        self._ocr = None
        self._last_good = None
