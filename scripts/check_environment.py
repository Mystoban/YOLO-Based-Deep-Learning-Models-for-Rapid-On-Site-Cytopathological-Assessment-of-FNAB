#!/usr/bin/env python3
"""Verify the Thesis project is ready to run."""
from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOLOV5 = ROOT / "yolov5"
CONFIG = YOLOV5 / "pipeline_config.json"
CLUSTER_ONNX = YOLOV5 / "finetuned_checkpoints" / "yolov5m_cluster.onnx"
CELL_ONNX = YOLOV5 / "finetuned_checkpoints" / "yolov5m_cell.onnx"


def main() -> int:
    checks: list[tuple[bool, str]] = []

    py = sys.version_info
    if py >= (3, 10):
        checks.append((True, f"Python {py.major}.{py.minor}.{py.micro}"))
    else:
        checks.append((False, f"Python {py.major}.{py.minor} — need 3.10+"))

    for label, path in (
        ("YOLOv5 utils", YOLOV5 / "utils" / "general.py"),
        ("YOLOv5 models", YOLOV5 / "models" / "common.py"),
        ("Pipeline config", CONFIG),
        ("Cluster ONNX", CLUSTER_ONNX),
        ("Cell ONNX", CELL_ONNX),
    ):
        checks.append((path.is_file(), f"{label}: {path.relative_to(ROOT)}"))

    venv_python = ROOT / ".venv" / ("Scripts" if platform.system() == "Windows" else "bin") / (
        "python.exe" if platform.system() == "Windows" else "python"
    )
    checks.append((venv_python.is_file(), f"Virtual env: {venv_python.relative_to(ROOT)}"))

    frontend_modules = ROOT / "frontend" / "node_modules"
    checks.append((frontend_modules.is_dir(), f"Frontend deps: {frontend_modules.relative_to(ROOT)}"))

    print(f"Thesis environment check ({platform.system()})\n")
    if py >= (3, 13):
        print("  [WARN] Python 3.13+ detected — if pip install fails, use Python 3.10–3.12\n")
    failed = 0
    for ok, msg in checks:
        tag = "OK  " if ok else "FAIL"
        print(f"  [{tag}] {msg}")
        if not ok:
            failed += 1

    print()
    if failed:
        print(f"{failed} check(s) failed. Run setup first:")
        if platform.system() == "Windows":
            print("  .\\scripts\\setup.ps1")
        else:
            print("  ./scripts/setup.sh")
        return 1

    print("All checks passed. Start the app with:")
    if platform.system() == "Windows":
        print("  .\\scripts\\start.ps1")
    else:
        print("  ./scripts/start.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
