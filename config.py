"""
Purple Sunbird Detection - Minimal Pipeline Configuration
RTX 3050 4GB VRAM optimized

Pipeline: NVDEC decode -> YOLO bird detection (CUDA) -> nest boundary check ->
OCR timestamp (burned-in HH:MM:SS) -> record detection events with timestamps.
"""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).parent.absolute()

# ============================
# Video Paths
# ============================
RGB_VIDEOS_DIR = BASE_DIR / "rgb_videos"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_VIDEO = RGB_VIDEOS_DIR / "nest_day01_camA.mp4"

# ============================
# Model Configuration
# ============================
CLASSES = ["male", "female"]  # Purple Sunbird male/female
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
MAX_DET = 10
DEVICE = "0"  # GPU device ID

# ============================
# Nest boundary (normalized coordinates)
# ============================
# Bird is "at nest" if its bounding box overlaps this rectangle.
NEST_ROI = {
    "x1": 0.42,
    "y1": 0.22,
    "x2": 0.55,
    "y2": 0.40,
}
# Expanded "near nest" zone around the nest boundary.
NEST_NEAR_MARGIN = 0.08

# ============================
# OCR Timestamp Configuration
# ============================
OCR_ENABLED = True
OCR_READ_EVERY_N_FRAMES = 100       # run OCR every N frames (~4s @ 25fps)
OCR_CONF_THRESHOLD = 0.5              # min OCR confidence to accept a timestamp
OCR_MAX_DRIFT_SECONDS = 2.0           # reject OCR reads that drift too far

# ============================
# NVIDIA Video Encode/Decode Configuration
# ============================
NVDEC_ENABLED = True                  # try NVIDIA NVDEC hardware decode
NVENC_ENABLED = True                  # try NVIDIA NVENC hardware encode
OUTPUT_VIDEO_CODEC = "mp4v"           # fallback codec for OpenCV VideoWriter
# Decode resolution for NVDEC pipe (0 = original resolution).
# Smaller = faster pipe transfer but less detail for detection.
# 960x540 = best balance (30+ FPS). 640x360 = max speed. 0 = full res.
NVDEC_WIDTH = 960
NVDEC_HEIGHT = 540

# ============================
# Logging
# ============================
LOG_RATE_LIMIT_SEC = 1.0

# ============================
# Ensure directories exist
# ============================
for d in [OUTPUTS_DIR, LOGS_DIR, MODELS_DIR, RGB_VIDEOS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
