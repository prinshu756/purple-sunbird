"""
Purple Sunbird pipeline: NVDEC decode -> vogel-video-analyzer bird detection (YOLO CUDA)
-> nest boundary check -> OCR timestamp (burned-in HH:MM:SS) -> NVENC encode -> events CSV.

All tunables are hard-coded defaults, overridable via CLI flags. No config.py dependency.

Usage:
    python inference/pipeline.py --video rgb_videos/your_video.mp4
    python inference/pipeline.py --video X.mp4 --weights models/best.pt --save-video
    python inference/pipeline.py --video X.mp4 --debug-strip     # save OCR crop to verify TS_ROI
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- settings (defaults)
MODEL_PATH = Path("models/best.pt")   # YOLO model (vogel-analyser uses COCO class 14 = bird)
CONF = 0.35
IOU = 0.45
MAX_DET = 10
DEVICE = "0"
IMGSZ = 640
BATCH = 8
DET_W = 960
DET_H = 540
NVDEC = True
NVENC = True
NEST = {"x1": 0.42, "y1": 0.22, "x2": 0.55, "y2": 0.40}
NEAR = 0.08
MIN_HITS = 3
MAX_GAP_SEC = 1.5
# Burned-in clock region (normalized). CHECK with --debug-strip.
TS_ROI = {"x1": 0.0, "y1": 0.0, "x2": 0.35, "y2": 0.07}
OCR_ENABLED = True
OCR_EVERY = 100
OCR_CONF = 0.5
OCR_DRIFT = 2.0
OUTPUTS_DIR = Path("outputs")
DEFAULT_VIDEO = None

# vogel-video-analyzer integration
VOGEL_CONF = 0.3          # bird detection confidence (vogel default)
VOGEL_TARGET_CLASS = 14   # COCO class 14 = bird
VOGEL_SAMPLE_RATE = 1     # analyze every frame

# ffmpeg binary location
FFMPEG = r"D:\Recordly\node_modules\ffmpeg-static\ffmpeg.exe"


# ---------------------------------------------------------------- video probe / decode
def probe(video: Path):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video}")
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n


def build_filter(src_w, src_h, use_strip):
    """ffmpeg pipe: downscaled detection frame + FULL-RES timestamp crop stacked vertically."""
    if not use_strip:
        return f"scale={DET_W}:{DET_H}", 0
    cw = (TS_ROI["x2"] - TS_ROI["x1"]) * src_w
    ch = (TS_ROI["y2"] - TS_ROI["y1"]) * src_h
    strip_h = max(32, int(round(DET_W * ch / cw / 2)) * 2)
    strip_h = min(strip_h, 256)
    vf = (
        f"split=2[a][b];[a]scale={DET_W}:{DET_H}[m];"
        f"[b]crop=iw*{TS_ROI['x2']-TS_ROI['x1']:.5f}:ih*{TS_ROI['y2']-TS_ROI['y1']:.5f}:"
        f"iw*{TS_ROI['x1']:.5f}:ih*{TS_ROI['y1']:.5f},scale={DET_W}:{strip_h}[t];"
        f"[m][t]vstack"
    )
    return vf, strip_h


def start_ffmpeg(video, vf, hw):
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error"]
    if hw:
        cmd += ["-hwaccel", "cuda"]
    cmd += ["-i", str(video), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)


def reader_thread(video, vf, total_h, q: queue.Queue, hw):
    """Decode video in background thread via ffmpeg (NVDEC if available)."""
    fsize = DET_W * total_h * 3
    proc = start_ffmpeg(video, vf, hw)
    first = proc.stdout.read(fsize)
    if len(first) < fsize and hw:
        proc.kill()
        print("[warn] NVDEC decode failed, falling back to CPU decode")
        proc = start_ffmpeg(video, vf, False)
        first = proc.stdout.read(fsize)
    idx, buf = 0, first
    while len(buf) == fsize:
        q.put((idx, np.frombuffer(buf, np.uint8).reshape(total_h, DET_W, 3)))
        idx += 1
        buf = proc.stdout.read(fsize)
    q.put(None)
    proc.wait()


# ---------------------------------------------------------------- timestamp clock
HMS = re.compile(r"(\d{1,2})\D{0,2}(\d{2})\D{0,2}(\d{2})")


def parse_hms(text):
    m = HMS.search(text)
    if not m:
        return None
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s if h < 24 and mi < 60 and s < 60 else None


def fmt(sec):
    sec = int(sec) % 86400
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class ClockOCR:
    """Reads burned-in HH:MM:SS clock from video frames via OCR (easyocr on GPU).

    Lazy-initializes the OCR reader in a background thread with a timeout,
    so the pipeline can start immediately without waiting for model downloads.
    """

    def __init__(self, init_timeout_sec: float = 10.0):
        self.reader = None
        self.kind = None
        self._ocr_tried = False
        self._init_done = False
        self._init_error = None
        self._thread = threading.Thread(target=self._init_ocr, daemon=True)
        self._thread.start()
        self._thread.join(timeout=init_timeout_sec)
        if not self._init_done:
            print(f"[warn] OCR init timed out after {init_timeout_sec}s. "
                  f"Using video-time clock only.", flush=True)

    def _init_ocr(self):
        try:
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=True, verbose=False)
            self.kind = "easyocr"
        except Exception as exc:
            self._init_error = str(exc)
            try:
                import pytesseract
                self.kind = "tesseract"
            except Exception:
                self.kind = None
        finally:
            self._init_done = True

    def _ensure_ocr(self):
        if self._ocr_tried:
            return
        self._ocr_tried = True
        if self._thread.is_alive():
            print("[warn] OCR init still running in background. "
                  "Using video-time clock only.", flush=True)
            self.kind = None
            self.reader = None
            return
        if self.kind == "easyocr":
            print("[info] easyocr OCR reader initialized", flush=True)
        elif self.kind == "tesseract":
            print("[info] tesseract OCR reader ready", flush=True)
        else:
            print(f"[warn] no OCR engine ({self._init_error}). "
                  f"Using video-time clock only.", flush=True)

    def read(self, strip):
        self._ensure_ocr()
        if self.kind is None:
            return None
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        best = None
        for img in (otsu, 255 - otsu):
            for text, conf in self._ocr(img):
                sec = parse_hms(text)
                if sec is not None and conf >= OCR_CONF and (best is None or conf > best[1]):
                    best = (sec, conf)
        return best[0] if best else None

    def _ocr(self, img):
        if self.kind == "easyocr":
            out = self.reader.readtext(img, allowlist="0123456789:", detail=1)
            return [(t, c) for _, t, c in out]
        import pytesseract
        t = pytesseract.image_to_string(
            img, config="--psm 7 -c tessedit_char_whitelist=0123456789:").strip()
        return [(t, 1.0)] if t else []


class Clock:
    """Wall-clock = frame_idx/fps + offset. OCR calibrates the offset."""

    def __init__(self, fps):
        self.fps, self.offset, self.cands, self.recent, self.rejected = fps, None, [], [], 0

    def feed(self, idx, ocr_sec):
        if ocr_sec is None:
            return
        off = ocr_sec - idx / self.fps
        if self.offset is None:
            self.cands = [c for c in self.cands if abs(c - off) < 86400 - OCR_DRIFT]
            if any(abs(c - off) <= OCR_DRIFT for c in self.cands):
                self.offset = float(np.median(self.cands + [off]))
            self.cands.append(off)
            return
        if abs(off - self.offset) <= OCR_DRIFT:
            self.recent = (self.recent + [off])[-7:]
            self.offset = float(np.median(self.recent))
        else:
            self.rejected += 1

    @property
    def locked(self):
        return self.offset is not None

    def at(self, idx):
        return fmt(idx / self.fps + (self.offset or 0.0))


# ---------------------------------------------------------------- bird detection (vogel-video-analyzer)
class BirdDetector:
    """Wraps vogel-video-analyzer's VideoAnalyzer for bird detection on CUDA."""

    def __init__(self, model_path: str, conf: float = VOGEL_CONF,
                 target_class: int = VOGEL_TARGET_CLASS, device: str = DEVICE):
        from vogel_video_analyzer import VideoAnalyzer
        self.analyzer = VideoAnalyzer(
            model_path=str(model_path),
            threshold=conf,
            target_class=target_class,
            identify_species=False,
        )
        self.conf = conf
        self.target_class = target_class
        self.device = device
        print(f"[info] Bird detector ready: vogel-video-analyzer on {device}", flush=True)

    def detect(self, frame: np.ndarray):
        """Return list of (x1, y1, x2, y2, conf, class_id) for birds."""
        results = self.analyzer.model(frame, verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if cls != self.target_class or conf < self.conf:
                    continue
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                detections.append((x1, y1, x2, y2, conf, cls))
        return detections


# ---------------------------------------------------------------- nest geometry
def overlap(box, r, margin=0.0):
    x1, y1, x2, y2 = box
    return not (x2 < r["x1"] - margin or x1 > r["x2"] + margin or
                y2 < r["y1"] - margin or y1 > r["y2"] + margin)


# ---------------------------------------------------------------- event tracking
@dataclass
class Event:
    cls: str
    first: int
    last: int
    conf_max: float = 0.0
    frames: int = 0
    at_nest: int = 0
    near_nest: int = 0


@dataclass
class EventTracker:
    cls: str
    max_gap: int
    min_hits: int = MIN_HITS
    active: Event | None = None
    pend_first: int | None = None
    pend_hits: int = 0
    gap: int = 0
    done: list = field(default_factory=list)

    def update(self, idx, det):
        if det is None:
            self.gap += 1
            if self.gap > self.max_gap:
                if self.active:
                    self.done.append(self.active)
                self.active, self.pend_first, self.pend_hits = None, None, 0
            return
        conf, at_nest, near = det
        self.gap = 0
        if self.active is None:
            if self.pend_first is None:
                self.pend_first = idx
            self.pend_hits += 1
            if self.pend_hits >= self.min_hits:
                self.active = Event(self.cls, self.pend_first, idx)
            else:
                return
        e = self.active
        e.last, e.frames = idx, e.frames + 1
        e.conf_max = max(e.conf_max, conf)
        e.at_nest += at_nest
        e.near_nest += near

    def close(self):
        if self.active:
            self.done.append(self.active)
            self.active = None


# ---------------------------------------------------------------- annotated output
class Writer:
    def __init__(self, path, fps):
        enc = "h264_nvenc" if NVENC else "libx264"
        self.p = subprocess.Popen(
            [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{DET_W}x{DET_H}", "-r", f"{fps}", "-i", "-", "-c:v", enc, "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame):
        try:
            self.p.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ---------------------------------------------------------------- main
def run(video: Path, weights: Path, save_video: bool, debug_strip: bool,
        max_frames: int | None = None):
    src_w, src_h, fps, n_frames = probe(video)
    use_strip = OCR_ENABLED
    vf, strip_h = build_filter(src_w, src_h, use_strip)
    total_h = DET_H + strip_h
    print(f"[info] {video.name}: {src_w}x{src_h} @ {fps:.2f}fps, {n_frames} frames | det {DET_W}x{DET_H}", flush=True)

    detector = BirdDetector(str(weights), conf=VOGEL_CONF,
                            target_class=VOGEL_TARGET_CLASS, device=DEVICE)

    ocr = ClockOCR()
    clock = Clock(fps)
    max_gap = int(MAX_GAP_SEC * fps)
    trackers = {"bird": EventTracker("bird", max_gap)}
    writer = Writer(OUTPUTS_DIR / f"{video.stem}_annotated.mp4", fps) if save_video else None

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    q: queue.Queue = queue.Queue(maxsize=64)
    threading.Thread(target=reader_thread, args=(video, vf, total_h, q, NVDEC), daemon=True).start()

    t0, done, batch, saved_dbg, frames_processed = time.time(), False, [], False, 0

    def process(batch):
        for (idx, frame) in batch:
            main = frame[:DET_H]
            detections = detector.detect(main)

            best = None
            best_conf = 0.0
            for (x1, y1, x2, y2, conf, cls) in detections:
                at_nest = overlap((x1, y1, x2, y2), NEST)
                near = overlap((x1, y1, x2, y2), NEST, NEAR)
                if conf > best_conf:
                    best_conf = conf
                    best = (conf, at_nest, near, (x1, y1, x2, y2))

            trackers["bird"].update(idx, None if best is None else best[:3])

            if writer:
                img = main.copy()
                if best is not None:
                    conf, at_nest, near, box = best
                    x1, y1, x2, y2 = [int(v) for v in box]
                    color = (0, 255, 0) if at_nest else (0, 165, 255)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, f"bird {conf:.2f}", (x1, max(15, y1 - 5)),
                                0, 0.6, (255, 255, 255), 2)
                cv2.putText(img, clock.at(idx), (10, DET_H - 12), 0, 0.8, (255, 255, 0), 2)
                writer.write(img)

    while not done:
        item = q.get()
        if item is None:
            done = True
        else:
            idx, frame = item
            frames_processed += 1
            if use_strip and idx % OCR_EVERY == 0:
                strip = frame[DET_H:]
                if debug_strip and not saved_dbg:
                    cv2.imwrite(str(OUTPUTS_DIR / "debug_timestamp_strip.png"), strip)
                    saved_dbg = True
                clock.feed(idx, ocr.read(strip))
            batch.append((idx, frame))
        if len(batch) >= BATCH or (done and batch):
            process(batch)
            last = batch[-1][0]
            batch = []
            if max_frames and frames_processed >= max_frames:
                done = True
            elif last % 500 < BATCH:
                elapsed = time.time() - t0
                print(f"[prog] frame {last}/{n_frames}  {frames_processed / max(elapsed, 1e-6):.1f} fps  "
                      f"clock={'OCR-locked' if clock.locked else 'video-time'}", flush=True)

    for tr in trackers.values():
        tr.close()
    if writer:
        writer.close()

    elapsed = time.time() - t0
    events = trackers["bird"].done
    out_csv = OUTPUTS_DIR / f"{video.stem}_events.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "start_time", "end_time", "start_frame", "end_frame", "duration_s",
                    "max_conf", "frames_detected", "frames_at_nest", "frames_near_nest", "time_source"])
        for e in events:
            w.writerow(["bird", clock.at(e.first), clock.at(e.last), e.first, e.last,
                        round((e.last - e.first) / fps, 2), round(e.conf_max, 3), e.frames,
                        e.at_nest, e.near_nest, "ocr" if clock.locked else "video_time"])
    summary = {"video": video.name, "frames_processed": frames_processed, "events": len(events),
               "processing_fps": round(frames_processed / elapsed, 1),
               "clock_locked": clock.locked, "ocr_rejected": clock.rejected}
    (OUTPUTS_DIR / f"{video.stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] {summary}", flush=True)
    print(f"[done] {out_csv}", flush=True)
    if not clock.locked and use_strip:
        print("[warn] OCR never locked: run with --debug-strip and fix TS_ROI in this file", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    ap.add_argument("--weights", type=Path, default=MODEL_PATH)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--debug-strip", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Stop after N frames (testing)")
    a = ap.parse_args()
    run(a.video, a.weights, a.save_video, a.debug_strip, a.max_frames)
