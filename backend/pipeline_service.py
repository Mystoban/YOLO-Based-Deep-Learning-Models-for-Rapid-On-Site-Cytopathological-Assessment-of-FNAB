from __future__ import annotations

import base64
import io
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.config import PIPELINE_CONFIG, UPLOADS_DIR, YOLOV5_DIR

if str(YOLOV5_DIR) not in sys.path:
    sys.path.insert(0, str(YOLOV5_DIR))

from run_yolov5_pipeline import build_models, load_config  # noqa: E402
from yolov5_pipeline_onnx import infer_with_cluster_gate  # noqa: E402


class PipelineService:
    def __init__(self) -> None:
        self._cluster_model = None
        self._cell_model = None
        self._config: dict[str, Any] = {}
        self._config_path = PIPELINE_CONFIG
        self._error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._cluster_model is not None and self._cell_model is not None

    def load(self, config_path: Path | None = None) -> dict[str, Any]:
        self._config_path = Path(config_path or PIPELINE_CONFIG)
        self._config = load_config(self._config_path)
        base = self._config_path.parent
        for key in ("cluster_weights", "cell_weights"):
            p = Path(self._config[key])
            if not p.is_absolute():
                self._config[key] = str((base / p).resolve())
        self._cluster_model, self._cell_model = build_models(self._config)
        self._error = None
        return self.status()

    def status(self) -> dict[str, Any]:
        cluster = Path(self._config.get("cluster_weights", ""))
        cell = Path(self._config.get("cell_weights", ""))
        return {
            "pipeline_loaded": self.is_ready,
            "yolo_utils": (YOLOV5_DIR / "utils").is_dir(),
            "yolov5_dir": str(YOLOV5_DIR.resolve()),
            "config_path": str(self._config_path.resolve()),
            "config": self._config,
            "cluster_weights_exists": cluster.is_file(),
            "cell_weights_exists": cell.is_file(),
            "error": self._error,
        }

    def update_runtime_params(
        self,
        conf_cluster: float | None = None,
        conf_cell: float | None = None,
        iou: float | None = None,
        expand_px: int | None = None,
    ) -> dict[str, Any]:
        if conf_cluster is not None:
            self._config["conf_cl"] = conf_cluster
        if conf_cell is not None:
            self._config["conf_cell"] = conf_cell
        if iou is not None:
            self._config["iou"] = iou
        if expand_px is not None:
            self._config["expand_px"] = expand_px
        return self._config

    def predict_pil(self, image: Image.Image, filename: str = "upload") -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("Pipeline not loaded")

        suffix = Path(filename).suffix or ".jpg"
        temp_path = UPLOADS_DIR / f"{uuid.uuid4().hex}{suffix}"
        image.convert("RGB").save(temp_path)

        try:
            kept_boxes, kept_confs, polys, canvas, stats = infer_with_cluster_gate(
                str(temp_path),
                cluster_model=self._cluster_model,
                cell_model=self._cell_model,
                conf_cl=float(self._config.get("conf_cl", 0.2)),
                conf_cell=float(self._config.get("conf_cell", 0.1)),
                iou=float(self._config.get("iou", 0.4)),
                mode=self._config.get("mode", "center"),
                iou_gate=float(self._config.get("iou_gate", 0.1)),
                expand_px=int(self._config.get("expand_px", 10)),
                keep_if_no_cluster=bool(self._config.get("keep_if_no_cluster", False)),
            )
        finally:
            temp_path.unlink(missing_ok=True)

        overall = "ADEQUATE" if stats.get("adequate") else "INADEQUATE"
        clusters = []
        for i, poly in enumerate(polys):
            count = 0
            poly_int = poly.astype(np.int32)
            for box in kept_boxes:
                cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
                if cv2.pointPolygonTest(poly_int, (float(cx), float(cy)), False) >= 0:
                    count += 1
            clusters.append({
                "cluster_id": i + 1,
                "cell_count": count,
                "adequacy": "ADEQUATE" if count >= 15 else "INADEQUATE",
                "polygon": poly.tolist(),
            })

        cells = [
            {
                "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                "confidence": round(float(c), 4),
            }
            for b, c in zip(kept_boxes, kept_confs)
        ]

        original_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        return {
            "image_name": filename,
            "overall_adequacy": overall,
            "total_cells_raw": stats.get("cells_total", 0),
            "total_cells_filtered": stats.get("cells_kept", 0),
            "stats": stats,
            "clusters": clusters,
            "cells": cells,
            "original": pil_to_base64(image),
            "annotated": ndarray_to_base64(canvas),
        }


pipeline_service = PipelineService()


def pil_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt, quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ndarray_to_base64(bgr: np.ndarray, fmt: str = "JPEG") -> str:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format=fmt, quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def try_load_pipeline() -> None:
    try:
        if not (YOLOV5_DIR / "utils").is_dir():
            pipeline_service._error = (
                "YOLOv5 repo missing. See yolov5/SETUP.txt"
            )
            return
        if not PIPELINE_CONFIG.is_file():
            pipeline_service._error = f"Config not found: {PIPELINE_CONFIG}"
            return
        cfg = load_config(PIPELINE_CONFIG)
        base = PIPELINE_CONFIG.parent
        for key in ("cluster_weights", "cell_weights"):
            p = Path(cfg[key])
            if not p.is_absolute():
                p = base / p
            if not p.is_file():
                pipeline_service._error = (
                    f"ONNX weights missing: {p.resolve()}\n"
                    "Place yolov5m_cluster.onnx and yolov5m_cell.onnx in yolov5/finetuned_checkpoints/"
                )
                return
        pipeline_service.load()
        print("Thesis ONNX pipeline loaded.")
    except Exception as exc:
        pipeline_service._error = str(exc)
        print(f"[warn] Pipeline load failed: {exc}")
