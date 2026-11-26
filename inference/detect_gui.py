"""
Purple Sunbird Detection - MAXIMUM FPS Pipeline

Pipeline: NVDEC decode (GPU) -> YOLO bird detection (CUDA FP16) -> nest boundary
check -> OCR timestamp (burned-in HH:MM:SS) -> NVENC encode (GPU) -> record events

Speed optimizations:
  - NVDEC hardware decode + NVENC hardware encode
  - PyTorch CUDA FP16 half precision
  - Frame skipping (process every Nth frame, interpolate between)
  - Configurable input resolution (smaller = faster)
  - ROI-focused nest boundary detection
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (  # noqa: E402
    CLASSES, CONF_THRESHOLD, DEVICE, IOU_THRESHOLD, MAX_DET,
    LOG_RATE_LIMIT_SEC, MODELS_DIR, NEST_NEAR_MARGIN, NEST_ROI,
    NVDEC_ENABLED, NVDEC_HEIGHT, NVDEC_WIDTH, NVENC_ENABLED,
    OCR_CONF_THRESHOLD, OCR_ENABLED, OCR_MAX_DRIFT_SECONDS,
    OCR_READ_EVERY_N_FRAMES, OUTPUTS_DIR, OUTPUT_VIDEO_CODEC,
    RGB_VIDEOS_DIR,
)
from detector import BirdDetector, iou_xyxy  # noqa: E402
from ocr_timestamp import OcrTimestampReader  # noqa: E402
from nv_video import NvVideoCapture, NvVideoWriter, get_video_backend_info  # noqa: E402


def rate_limited(msg: str) -> None:
    now = time.time()
    if not hasattr(rate_limited, "_last"):
        rate_limited._last = 0.0
    if now - rate_limited._last >= LOG_RATE_LIMIT_SEC:
        print(msg)
        rate_limited._last = now


def default_video():
    preferred = RGB_VIDEOS_DIR / "nest_day01_camA.mp4"
    if preferred.exists():
        return preferred
    videos = sorted(RGB_VIDEOS_DIR.glob("*.mp4"))
    return videos[0] if videos else None


def default_model():
    for name in ("purple_sunbird_best.pt", "purple_sunbird_best.onnx", "yolov8n.pt"):
        p = MODELS_DIR / name
        if p.exists():
            return p
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Purple Sunbird detect (max FPS)")
    parser.add_argument("--video", default=None, help="Input video path")
    parser.add_argument("--model", default=None, help="Model path (pt or onnx)")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--no-gui", action="store_true",
                        help="Headless: process video, write outputs, no windows")
    parser.add_argument("--ocr-timestamp", action="store_true",
                        help="Read burned-in HH:MM:SS timestamps from footage via OCR "
                             "(replaces manual offset)")
    parser.add_argument("--write-output-video", action="store_true",
                        help="Write annotated output video (uses NVENC if available)")
    parser.add_argument("--skip-frames", type=int, default=1,
                        help="Process every Nth frame (1=every frame, 3=every 3rd, etc.)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="YOLO input resolution (smaller=faster, 320/160 for max speed)")
    parser.add_argument("--decode-width", type=int, default=NVDEC_WIDTH,
                        help="NVDEC decode width (0=original, smaller=faster pipe transfer)")
    parser.add_argument("--decode-height", type=int, default=NVDEC_HEIGHT,
                        help="NVDEC decode height (0=original, smaller=faster pipe transfer)")
    parser.add_argument("--no-fp16", action="store_true",
                        help="Disable FP16 half precision")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop after N frames (testing)")
    return parser.parse_args()


class NestBoundary:
    """Nest boundary + near zone from normalized config coords."""

    def __init__(self, frame_height: int, frame_width: int):
        self.h = frame_height
        self.w = frame_width
        x1 = NEST_ROI["x1"] * frame_width
        y1 = NEST_ROI["y1"] * frame_height
        x2 = NEST_ROI["x2"] * frame_width
        y2 = NEST_ROI["y2"] * frame_height
        self.nest = (x1, y1, x2, y2)
        mx = NEST_NEAR_MARGIN * frame_width
        my = NEST_NEAR_MARGIN * frame_height
        self.near = (x1 - mx, y1 - my, x2 + mx, y2 + my)

    def bird_at_nest(self, box) -> bool:
        return iou_xyxy(box, self.nest) > 0.0

    def bird_near_nest(self, box) -> bool:
        return iou_xyxy(box, self.near) > 0.0

    def draw(self, img) -> None:
        n1 = (int(self.nest[0]), int(self.nest[1]))
        n2 = (int(self.nest[2]), int(self.nest[3]))
        cv2.rectangle(img, n1, n2, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, "NEST", n1, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2, cv2.LINE_AA)
        a1 = (int(self.near[0]), int(self.near[1]))
        a2 = (int(self.near[2]), int(self.near[3]))
        cv2.rectangle(img, a1, a2, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "NEAR", a1, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)


def format_clock(seconds: float) -> str:
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


class App:
    def __init__(self, args):
        self.args = args
        self.video_path = Path(args.video) if args.video else default_video()
        if self.video_path is None or not self.video_path.exists():
            raise SystemExit("No video found. Pass --video path/to/video.mp4")
        self.video_stem = self.video_path.stem
        self.model_path = Path(args.model) if args.model else default_model()
        if self.model_path is None:
            raise SystemExit("No model found in MODELS_DIR")
        self.conf = args.conf
        self.iou = args.iou
        self.no_gui = args.no_gui
        self.use_ocr_timestamp = args.ocr_timestamp and OCR_ENABLED
        self.write_output_video = args.write_output_video
        self.skip_frames = args.skip_frames
        self.imgsz = args.imgsz
        self.fp16 = not args.no_fp16
        self.stopped = False
        self.paused = False

        if self.use_ocr_timestamp:
            rate_limited("Timestamp source: OCR from footage (no manual offset).")
        else:
            rate_limited("Timestamp source: frame index (video seconds).")

        self.nv_info = get_video_backend_info()
        rate_limited(f"Video backends: decode={self.nv_info.decode_backend}, "
                     f"encode={self.nv_info.encode_backend}. {self.nv_info.notes}")
        rate_limited(f"Speed settings: skip={self.skip_frames}, imgsz={self.imgsz}, "
                     f"fp16={self.fp16}")

        self.detector = BirdDetector(str(self.model_path), conf=self.conf,
                                     iou=self.iou, max_det=MAX_DET,
                                     device=DEVICE, img_size=self.imgsz,
                                     fp16=self.fp16, skip_frames=self.skip_frames)

        self.cap: Optional[NvVideoCapture] = None
        self.video_fps = 25.0
        self.frame_width = 0
        self.frame_height = 0
        self.total_frames = 0
        self.frame_idx = 0
        self.start_time = None

        self.nest: Optional[NestBoundary] = None
        self.ocr_reader: Optional[OcrTimestampReader] = None

        # Events output
        self.run_dir = OUTPUTS_DIR / self.video_stem
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "events.csv"
        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "event_id", "start_frame", "end_frame",
            "start_ts", "end_ts", "duration_s",
            "clock_start", "clock_end", "status",
        ])
        self._events = []
        self._active_event = None
        self._event_id = 0

        # Output video writer
        self.video_writer: Optional[NvVideoWriter] = None

        # GUI state
        self._ocr_clock_hms = ""
        self._ocr_clock_conf = 0.0
        self._ocr_clock_ok = False
        self._last_detections = []

    # ---------------------------------------------------------------- run
    def run(self):
        self.cap = NvVideoCapture(str(self.video_path), prefer_nvdec=NVDEC_ENABLED,
                                  decode_width=self.args.decode_width,
                                  decode_height=self.args.decode_height)
        if not self.cap.open():
            raise SystemExit(f"Could not open video: {self.video_path}")
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.nest = NestBoundary(self.frame_height, self.frame_width)

        if self.use_ocr_timestamp:
            self.ocr_reader = OcrTimestampReader(
                video_fps=self.video_fps,
                read_every_n_frames=OCR_READ_EVERY_N_FRAMES,
                conf_threshold=OCR_CONF_THRESHOLD,
                max_drift_seconds=OCR_MAX_DRIFT_SECONDS,
                enabled=True,
            )
            # Pre-initialize OCR to avoid first-frame delay
            self.ocr_reader._ensure_ocr()

        if self.write_output_video:
            out_path = self.run_dir / f"{self.video_stem}_annotated.mp4"
            self.video_writer = NvVideoWriter(
                out_path, self.video_fps, self.frame_width, self.frame_height,
                prefer_nvenc=NVENC_ENABLED, codec=OUTPUT_VIDEO_CODEC)
            self.video_writer.open()

        if not self.no_gui:
            cv2.namedWindow("Purple Sunbird Detection", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Purple Sunbird Detection", 1280, 720)
            print("Controls: q quit | s screenshot | p pause")

        self.start_time = time.time()
        try:
            self._loop()
        except KeyboardInterrupt:
            rate_limited("Ctrl-C: flushing...")
        finally:
            self._shutdown()

    # ---------------------------------------------------------------- loop
    def _loop(self):
        while not self.stopped:
            if not self.paused:
                ok, frame = self.cap.read_frame()
                if not ok:
                    break
                self.frame_idx += 1
                self._process_frame(frame)
                self._render(frame)
                if self.video_writer is not None:
                    self.video_writer.write_frame(frame)
                if self.no_gui and self.frame_idx % 10 == 0:
                    elapsed = time.time() - self.start_time
                    fps = self.frame_idx / max(1e-6, elapsed)
                    rate_limited(
                        f"Frame {self.frame_idx}/{self.total_frames} "
                        f"({fps:.1f} fps)"
                    )
                if self.args.max_frames and self.frame_idx >= self.args.max_frames:
                    break
                if not self.no_gui:
                    disp = frame
                    if disp.shape[1] > 1600:
                        scale = 1600 / disp.shape[1]
                        disp = cv2.resize(disp, None, fx=scale, fy=scale)
                    cv2.imshow("Purple Sunbird Detection", disp)

            if self.no_gui:
                continue

            key = cv2.waitKey(0 if self.paused else 1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                self.paused = not self.paused
            elif key == ord("s"):
                shot = OUTPUTS_DIR / f"screenshot_{self.video_stem}_{self.frame_idx}.jpg"
                cv2.imwrite(str(shot), frame)
                rate_limited(f"Screenshot: {shot}")

    def _process_frame(self, frame):
        # Timestamp: OCR clock or frame-index seconds
        video_now_s = self.frame_idx / self.video_fps
        if self.use_ocr_timestamp and self.ocr_reader is not None:
            ocr_ts = self.ocr_reader.read(frame, self.frame_idx)
            now_s = ocr_ts.clock_seconds
            self._ocr_clock_hms = ocr_ts.clock_hms
            self._ocr_clock_conf = ocr_ts.conf
            self._ocr_clock_ok = ocr_ts.ok
        else:
            now_s = video_now_s
            self._ocr_clock_hms = ""
            self._ocr_clock_conf = 0.0
            self._ocr_clock_ok = False

        # Detect birds (YOLO on CUDA FP16)
        detections = self.detector.detect(frame, self.frame_idx)
        self._last_detections = detections

        # Check nest boundary
        bird_at_nest = False
        bird_near = False
        best_box = None
        best_conf = 0.0
        for (x1, y1, x2, y2, conf, cls) in detections:
            if self.nest.bird_at_nest((x1, y1, x2, y2)):
                bird_at_nest = True
                best_box = (x1, y1, x2, y2)
                best_conf = conf
                break
            if self.nest.bird_near_nest((x1, y1, x2, y2)):
                bird_near = True
                if best_box is None or conf > best_conf:
                    best_box = (x1, y1, x2, y2)
                    best_conf = conf

        status = "AT_NEST" if bird_at_nest else ("NEAR_NEST" if bird_near else "ABSENT")

        # State machine: start/end events
        if status != "ABSENT" and self._active_event is None:
            self._event_id += 1
            self._active_event = {
                "event_id": self._event_id,
                "start_frame": self.frame_idx,
                "start_ts": now_s,
                "status": status,
                "box": best_box,
                "conf": best_conf,
            }
        elif status == "ABSENT" and self._active_event is not None:
            ev = self._active_event
            ev["end_frame"] = self.frame_idx
            ev["end_ts"] = now_s
            ev["duration_s"] = now_s - ev["start_ts"]
            ev["clock_start"] = format_clock(ev["start_ts"])
            ev["clock_end"] = format_clock(now_s)
            self._events.append(ev)
            self._csv_writer.writerow([
                ev["event_id"], ev["start_frame"], ev["end_frame"],
                round(ev["start_ts"], 3), round(ev["end_ts"], 3),
                round(ev["duration_s"], 3),
                ev["clock_start"], ev["clock_end"], ev["status"],
            ])
            self._csv_file.flush()
            self._active_event = None
        elif self._active_event is not None and status != self._active_event["status"]:
            self._active_event["status"] = status
            if best_box is not None:
                self._active_event["box"] = best_box
                self._active_event["conf"] = best_conf

    def _render(self, frame):
        try:
            self.nest.draw(frame)
        except Exception as e:
            print(f"Nest draw error: {e}, nest={self.nest.nest if self.nest else None}")

        # Draw bird boxes (use cached detections from _process_frame)
        for (x1, y1, x2, y2, conf, cls) in self._last_detections:
            try:
                color = (0, 255, 0) if self.nest.bird_at_nest((x1, y1, x2, y2)) else (0, 255, 255)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{CLASSES[cls] if cls < len(CLASSES) else 'bird'} {conf:.2f}"
                cv2.putText(frame, label, (int(x1), max(18, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            except Exception as e:
                print(f"Box draw error: {e}, box=({x1},{y1},{x2},{y2})")

        # OCR clock overlay
        if self.use_ocr_timestamp:
            hms = self._ocr_clock_hms
            conf = self._ocr_clock_conf
            ok = self._ocr_clock_ok
            label = f"OCR clock: {hms} ({conf:.2f})" if ok else "OCR clock: --:--:--"
            cv2.putText(frame, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255) if ok else (100, 100, 100), 2, cv2.LINE_AA)

        # Active event overlay
        if self._active_event is not None:
            elapsed = (self.frame_idx / self.video_fps) - self._active_event["start_ts"]
            label = f"EVENT #{self._active_event['event_id']} {self._active_event['status']} {elapsed:.1f}s"
            cv2.putText(frame, label, (16, 64), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2, cv2.LINE_AA)

        # Stats
        t = self.frame_idx / self.video_fps
        cv2.putText(frame, f"Frame: {self.frame_idx}/{self.total_frames}  "
                         f"Time: {t:.1f}s  Events: {len(self._events)}",
                    (16, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # ---------------------------------------------------------------- shutdown
    def _shutdown(self):
        # Close any active event
        if self._active_event is not None:
            now_s = self.frame_idx / self.video_fps
            ev = self._active_event
            ev["end_frame"] = self.frame_idx
            ev["end_ts"] = now_s
            ev["duration_s"] = now_s - ev["start_ts"]
            ev["clock_start"] = format_clock(ev["start_ts"])
            ev["clock_end"] = format_clock(now_s)
            self._events.append(ev)
            self._csv_writer.writerow([
                ev["event_id"], ev["start_frame"], ev["end_frame"],
                round(ev["start_ts"], 3), round(ev["end_ts"], 3),
                round(ev["duration_s"], 3),
                ev["clock_start"], ev["clock_end"], ev["status"],
            ])
            self._csv_file.flush()
            self._active_event = None

        self._csv_file.close()

        if self.ocr_reader is not None:
            self.ocr_reader.close()
        if self.video_writer is not None:
            self.video_writer.release()
        if self.cap is not None:
            self.cap.release()
        if not self.no_gui:
            cv2.destroyAllWindows()

        total_duration = sum(ev["duration_s"] for ev in self._events)
        elapsed = time.time() - self.start_time if self.start_time else 0
        overall_fps = self.frame_idx / max(1e-6, elapsed)
        summary = {
            "video": str(self.video_path),
            "model": str(self.model_path),
            "frames_processed": self.frame_idx,
            "video_seconds": round(self.frame_idx / self.video_fps, 2),
            "decode_backend": self.nv_info.decode_backend,
            "encode_backend": self.nv_info.encode_backend,
            "ocr_reads": self.ocr_reader._read_count if self.ocr_reader else 0,
            "skip_frames": self.skip_frames,
            "imgsz": self.imgsz,
            "fp16": self.fp16,
            "overall_fps": round(overall_fps, 1),
            "total_events": len(self._events),
            "total_event_duration_s": round(total_duration, 2),
            "use_ocr_timestamp": self.use_ocr_timestamp,
        }
        summary_path = self.run_dir / "session.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print("\nSESSION SUMMARY")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"  Events CSV: {self.csv_path}")
        print(f"  Session JSON: {summary_path}")


def main():
    args = parse_args()
    app = App(args)
    app.run()


if __name__ == "__main__":
    main()
