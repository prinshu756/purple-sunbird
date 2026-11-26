"""
NvVideo: NVIDIA hardware-accelerated video decode/encode wrapper.

Attempts to use NVIDIA NVDEC (decode) and NVENC (encode) for faster
computation on RTX GPUs. Falls back to standard OpenCV CPU-based
VideoCapture/VideoWriter when NVIDIA codecs are unavailable.

Since this environment does not have ffmpeg with nvdec/nvenc built-in
and OpenCV was compiled without CUDA video codec support, the fallback
uses cv2.VideoCapture / cv2.VideoWriter (CPU). Inference itself already
runs on GPU via ONNX Runtime CUDA / TensorRT execution providers.
"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import LOGS_DIR, LOG_RATE_LIMIT_SEC


def rate_limited(msg: str) -> None:
    now = time.time()
    if not hasattr(rate_limited, "_last"):
        rate_limited._last = 0.0
    if now - rate_limited._last >= LOG_RATE_LIMIT_SEC:
        print(msg)
        rate_limited._last = now


@dataclass
class VideoBackendInfo:
    """Describes which video backend is active."""
    decode_backend: str   # "nvdec" | "ffmpeg" | "opencv-cpu"
    encode_backend: str   # "nvenc" | "ffmpeg" | "opencv-cpu" | "none"
    using_gpu_decode: bool
    using_gpu_encode: bool
    notes: str = ""


class NvVideoCapture:
    """Video reader with optional NVIDIA NVDEC hardware decode.

    Tries, in order:
      1. ffmpeg with nvdec (if ffmpeg binary available with nvdec)
      2. cv2.VideoCapture (CPU decode, GPU inference still on GPU via ONNX)
    """

    def __init__(self, video_path: str | Path, prefer_nvdec: bool = True,
                 decode_width: int = 0, decode_height: int = 0):
        self.video_path = str(video_path)
        self.prefer_nvdec = prefer_nvdec
        self.decode_width = decode_width
        self.decode_height = decode_height
        # Actual output dimensions from ffmpeg pipe (after any scaling)
        self.pipe_width = 0
        self.pipe_height = 0
        self.cap: Optional[cv2.VideoCapture] = None
        self.ffmpeg_proc: Optional[subprocess.Popen] = None
        self.ffmpeg_pipe: Optional[object] = None
        self.backend = "opencv-cpu"
        self.using_gpu_decode = False
        self.fps = 25.0
        self.width = 0
        self.height = 0
        self.total_frames = 0
        self.frame_idx = 0
        self._opened = False

    def open(self) -> bool:
        # Try ffmpeg nvdec first if preferred
        if self.prefer_nvdec and self._try_ffmpeg_nvdec():
            self.backend = "nvdec"
            self.using_gpu_decode = True
            self._opened = True
            rate_limited(f"Video decode: NVIDIA NVDEC (ffmpeg nvdec) for {self.video_path}")
            return True

        # Fall back to OpenCV VideoCapture
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            rate_limited(f"Video decode: FAILED to open {self.video_path}")
            return False

        self.backend = "opencv-cpu"
        self.using_gpu_decode = False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._opened = True
        rate_limited(f"Video decode: OpenCV CPU (no nvdec available) - "
                     f"{self.width}x{self.height} @ {self.fps:.1f}fps, "
                     f"{self.total_frames} frames")
        return True

    def _try_ffmpeg_nvdec(self) -> bool:
        """Try to open video via ffmpeg with nvdec hardware decode."""
        ffmpeg = self._find_ffmpeg()
        if ffmpeg is None:
            return False
        # Probe first to get stream info
        try:
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-f", "null", "-i", self.video_path],
                capture_output=True, text=True, timeout=15
            )
            # ffmpeg returns 0 with -f null
            # Check if nvdec/cuvid decoder is available
            decoders = subprocess.run(
                [ffmpeg, "-hide_banner", "-decoders"],
                capture_output=True, text=True, timeout=15
            )
            decoders_lower = decoders.stdout.lower()
            if "nvdec" not in decoders_lower and "cuvid" not in decoders_lower:
                return False
        except Exception:
            return False

        # Build ffmpeg command: decode with nvdec/cuvid, output raw BGR24 to pipe
        # Note: omit -hwaccel_output_format cuda to let ffmpeg auto-download
        # CUDA frames to CPU memory for rawvideo output.
        # Decode at target width/height to minimize pipe data transfer.
        out_w = self.decode_width
        out_h = self.decode_height
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda",
            "-c:v", h264_codec := self._probe_codec(ffmpeg, self.video_path),
            "-i", self.video_path,
        ]
        if out_w and out_h:
            cmd.extend(["-vf", f"scale={out_w}:{out_h}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, bufsize=10**7)
            # Store the exact output dimensions (after scaling)
            self.pipe_width = out_w
            self.pipe_height = out_h
            # If no scaling requested, probe original dimensions
            if not (out_w and out_h):
                self._probe_pipe_dims(ffmpeg)
            self.ffmpeg_proc = proc
            self.ffmpeg_pipe = proc.stdout
            rate_limited(
                f"ffmpeg nvdec pipeline started ({self.pipe_width}x{self.pipe_height}).")
            return True
        except Exception:
            return False

    @staticmethod
    def _find_ffmpeg() -> Optional[str]:
        # 1. Check PATH
        for name in ("ffmpeg", "ffmpeg.exe"):
            try:
                result = subprocess.run([name, "-version"],
                                        capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    return name
            except Exception:
                continue
        # 2. Check common Windows locations
        for pth in (r"C:\ffmpeg\bin\ffmpeg.exe",
                    r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"):
            if os.path.exists(pth):
                return pth
        # 3. Check common node_modules / bundled locations
        candidate_roots = [
            r"D:\Recordly\node_modules\ffmpeg-static",
            r"D:\animated_shorts\node_modules\@remotion\compositor-win32-x64-msvc",
        ]
        for root in candidate_roots:
            exe = os.path.join(root, "ffmpeg.exe")
            if os.path.exists(exe):
                return exe
        # 4. Walk D:\ for ffmpeg.exe (bounded depth)
        for root in ("D:\\", "C:\\"):
            try:
                for dirpath, dirnames, filenames in os.walk(root):
                    depth = dirpath[len(root):].count(os.sep)
                    if depth > 5:
                        dirnames[:] = []
                        continue
                    for f in filenames:
                        if f.lower() == "ffmpeg.exe":
                            pth = os.path.join(dirpath, f)
                            try:
                                result = subprocess.run([pth, "-version"],
                                                        capture_output=True, text=True, timeout=5)
                                if result.returncode == 0:
                                    return pth
                            except Exception:
                                continue
            except Exception:
                pass
        return None

    @staticmethod
    def _probe_codec(ffmpeg: str, video_path: str) -> str:
        """Probe the video and return the matching cuvid decoder name."""
        try:
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-f", "null", "-i", video_path],
                capture_output=True, text=True, timeout=15
            )
            output = result.stderr.lower()
            if "hevc" in output and "hevc_cuvid" in output:
                return "hevc_cuvid"
            if "h264" in output and "h264_cuvid" in output:
                return "h264_cuvid"
        except Exception:
            pass
        # Fallback: check which cuvid decoders are available
        try:
            decoders = subprocess.run(
                [ffmpeg, "-hide_banner", "-decoders"],
                capture_output=True, text=True, timeout=10
            ).stdout
            if "hevc_cuvid" in decoders:
                return "hevc_cuvid"
            if "h264_cuvid" in decoders:
                return "h264_cuvid"
        except Exception:
            pass
        return "h264_cuvid"  # best guess

    def read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Return (ok, frame). Frame is BGR numpy array."""
        if not self._opened:
            return False, None

        if self.backend == "nvdec" and self.ffmpeg_pipe is not None:
            return self._read_ffmpeg_frame()
        return self._read_opencv_frame()

    def _probe_pipe_dims(self, ffmpeg: str) -> None:
        """Probe original video dimensions when no scaling is applied."""
        try:
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", self.video_path],
                capture_output=True, text=True, timeout=10
            )
            output = result.stderr
            import re
            m = re.search(r'(\d{3,4})x(\d{3,4})', output)
            if m:
                self.pipe_width = int(m.group(1))
                self.pipe_height = int(m.group(2))
        except Exception:
            pass

    def _read_ffmpeg_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        assert self.ffmpeg_pipe is not None
        # Use pipe dimensions (after scaling), not original video dims
        if self.pipe_width == 0 or self.pipe_height == 0:
            self._probe_pipe_dims(self._find_ffmpeg())
            if self.pipe_width == 0 or self.pipe_height == 0:
                return False, None

        frame_size = self.pipe_width * self.pipe_height * 3
        raw = self.ffmpeg_pipe.read(frame_size)
        if len(raw) < frame_size:
            return False, None
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(
            (self.pipe_height, self.pipe_width, 3))
        # np.frombuffer creates a read-only array; make a writable copy
        frame = frame.copy()
        self.frame_idx += 1
        return True, frame

    def _read_opencv_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        assert self.cap is not None
        ok, frame = self.cap.read()
        if ok:
            self.frame_idx += 1
            if self.fps == 25.0:
                self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
            if self.width == 0:
                self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if self.height == 0:
                self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return ok, frame

    def get(self, prop: int) -> float:
        if self.backend == "nvdec":
            if prop == cv2.CAP_PROP_FPS:
                return self.fps
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self.pipe_width)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self.pipe_height)
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self.total_frames)
            return 0.0
        if self.cap is not None:
            return self.cap.get(prop)
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.total_frames)
        return 0.0

    def release(self) -> None:
        if self.ffmpeg_proc is not None:
            try:
                self.ffmpeg_proc.terminate()
                self.ffmpeg_proc.wait(timeout=5)
            except Exception:
                try:
                    self.ffmpeg_proc.kill()
                except Exception:
                    pass
            self.ffmpeg_proc = None
            self.ffmpeg_pipe = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._opened = False


class NvVideoWriter:
    """Video writer with optional NVIDIA NVENC hardware encode.

    Tries, in order:
      1. ffmpeg with nvenc (if ffmpeg binary available with nvenc)
      2. cv2.VideoWriter (CPU encode)
    """

    def __init__(self, output_path: str | Path, fps: float,
                 width: int, height: int, prefer_nvenc: bool = True,
                 codec: str = "mp4v"):
        self.output_path = str(output_path)
        self.fps = fps
        self.width = width
        self.height = height
        self.prefer_nvenc = prefer_nvenc
        self.codec = codec
        self.writer: Optional[cv2.VideoWriter] = None
        self.ffmpeg_proc: Optional[subprocess.Popen] = None
        self.ffmpeg_pipe: Optional[object] = None
        self.backend = "none"
        self.using_gpu_encode = False
        self._opened = False
        self.frames_written = 0

    def open(self) -> bool:
        if self.prefer_nvenc and self._try_ffmpeg_nvenc():
            self.backend = "nvenc"
            self.using_gpu_encode = True
            self._opened = True
            rate_limited(f"Video encode: NVIDIA NVENC (ffmpeg nvenc) -> {self.output_path}")
            return True

        # Fall back to OpenCV VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, (self.width, self.height))
        if not self.writer.isOpened():
            rate_limited(f"Video encode: FAILED to open {self.output_path}")
            return False

        self.backend = "opencv-cpu"
        self.using_gpu_encode = False
        self._opened = True
        rate_limited(f"Video encode: OpenCV CPU (no nvenc available) -> {self.output_path}")
        return True

    def _try_ffmpeg_nvenc(self) -> bool:
        ffmpeg = NvVideoCapture._find_ffmpeg()
        if ffmpeg is None:
            return False
        encoders = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10
        ).stdout
        if "nvenc" not in encoders.lower():
            return False
        # Determine nvenc encoder name
        encoder = "h264_nvenc" if "h264_nvenc" in encoders.lower() else "hevc_nvenc"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
            "-c:v", encoder, "-preset", "p4", "-tune", "hq",
            "-pix_fmt", "yuv420p",
            self.output_path,
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL)
            self.ffmpeg_proc = proc
            self.ffmpeg_pipe = proc.stdin
            rate_limited(f"ffmpeg nvenc pipeline started ({encoder}).")
            return True
        except Exception:
            return False

    def write_frame(self, frame: np.ndarray) -> bool:
        if not self._opened:
            return False
        if self.backend == "nvenc" and self.ffmpeg_pipe is not None:
            try:
                self.ffmpeg_pipe.write(frame.tobytes())
                self.frames_written += 1
                return True
            except Exception:
                return False
        if self.writer is not None:
            ok = self.writer.write(frame)
            if ok:
                self.frames_written += 1
            return ok
        return False

    def release(self) -> None:
        if self.ffmpeg_proc is not None:
            try:
                if self.ffmpeg_pipe is not None:
                    self.ffmpeg_pipe.close()
                self.ffmpeg_proc.wait(timeout=10)
            except Exception:
                try:
                    self.ffmpeg_proc.kill()
                except Exception:
                    pass
            self.ffmpeg_proc = None
            self.ffmpeg_pipe = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self._opened = False


def get_video_backend_info() -> VideoBackendInfo:
    """Report which video backends are available."""
    ffmpeg = NvVideoCapture._find_ffmpeg()
    nvdec = False
    nvenc = False
    notes = []
    if ffmpeg is not None:
        try:
            dec = subprocess.run(
                [ffmpeg, "-hide_banner", "-decoders"],
                capture_output=True, text=True, timeout=10).stdout
            enc = subprocess.run(
                [ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=10).stdout
            nvdec = "nvdec" in dec.lower() or "cuvid" in dec.lower()
            nvenc = "nvenc" in enc.lower()
            if nvdec:
                notes.append("nvdec decode available")
            if nvenc:
                notes.append("nvenc encode available")
        except Exception:
            notes.append("ffmpeg probe failed")
    else:
        notes.append("ffmpeg not found")

    opencv_cuda = hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
    if opencv_cuda:
        notes.append("OpenCV CUDA device present")

    return VideoBackendInfo(
        decode_backend="nvdec" if nvdec else "opencv-cpu",
        encode_backend="nvenc" if nvenc else ("opencv-cpu" if True else "none"),
        using_gpu_decode=nvdec,
        using_gpu_encode=nvenc,
        notes="; ".join(notes) if notes else "CPU-only video I/O",
    )
