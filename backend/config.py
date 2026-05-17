import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
YOLOV5_DIR = BASE_DIR / "yolov5"
PIPELINE_CONFIG = Path(os.getenv("PIPELINE_CONFIG", YOLOV5_DIR / "pipeline_config.json"))
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
UPLOADS_DIR = BASE_DIR / "uploads"

UPLOADS_DIR.mkdir(exist_ok=True)
