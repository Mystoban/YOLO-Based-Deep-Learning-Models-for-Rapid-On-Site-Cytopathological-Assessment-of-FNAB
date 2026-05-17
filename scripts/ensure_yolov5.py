#!/usr/bin/env python3
"""Download YOLOv5 utils/models if missing (keeps custom Thesis files)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOLOV5 = ROOT / "yolov5"
REPO = "https://github.com/ultralytics/yolov5.git"
DIRS_TO_SYNC = ("utils", "models", "segment", "classify", "data")


def has_core() -> bool:
    return (YOLOV5 / "utils" / "general.py").is_file() and (YOLOV5 / "models" / "common.py").is_file()


def main() -> int:
    if has_core():
        print("YOLOv5 core files already present.")
        return 0

    print("YOLOv5 utils/models missing — fetching from Ultralytics (shallow clone)...")
    YOLOV5.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "upstream"
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO, str(dest)],
            check=True,
        )
        for name in DIRS_TO_SYNC:
            src = dest / name
            if not src.is_dir():
                continue
            dst = YOLOV5 / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  synced {name}/")

    if has_core():
        print("YOLOv5 core ready.")
        return 0

    print("ERROR: YOLOv5 sync failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
