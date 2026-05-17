"""
Hierarchical YOLOv5 ONNX pipeline:
- detect clusters with segmentation model
- detect cells with detection model
- keep only cells inside clusters
- draw ADEQUATE / INADEQUATE label
- save annotated outputs and CSV summary

Usage:
    python run_yolov5_pipeline.py --config pipeline_config.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from yolov5_pipeline_onnx import YOLOv5ClusterONNX, YOLOv5CellONNX, infer_with_cluster_gate


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def process_folder(
    input_dir,
    output_dir,
    cluster_model,
    cell_model,
    conf_cl=0.30,
    conf_cell=0.20,
    iou=0.4,
    mode="center",
    iou_gate=0.10,
    expand_px=10,
    keep_if_no_cluster=False,
    exts=None,
):
    """
    Process all images in a folder and save:
    - annotated image outputs
    - summary.csv
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if exts is None:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    rows = []

    for p in sorted(input_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() in exts):
            continue

        out_file = output_dir / p.name

        try:
            _, _, _, _, stats = infer_with_cluster_gate(
                str(p),
                cluster_model=cluster_model,
                cell_model=cell_model,
                conf_cl=conf_cl,
                conf_cell=conf_cell,
                iou=iou,
                mode=mode,
                iou_gate=iou_gate,
                expand_px=expand_px,
                save_path=str(out_file),
                keep_if_no_cluster=keep_if_no_cluster,
            )

            rows.append({
                "image": p.name,
                "clusters": stats.get("clusters"),
                "active_clusters": stats.get("active_clusters"),
                "good_clusters": stats.get("good_clusters"),
                "adequate": stats.get("adequate"),
                "cells_total": stats.get("cells_total"),
                "cells_kept": stats.get("cells_kept"),
            })

            print(
                f"✓ {p.name}: "
                f"C={stats.get('clusters')}, "
                f"good={stats.get('good_clusters')}, "
                f"cells kept {stats.get('cells_kept')}/{stats.get('cells_total')}"
            )

        except Exception as e:
            print(f"✗ {p.name}: {e}")
            rows.append({
                "image": p.name,
                "clusters": None,
                "active_clusters": None,
                "good_clusters": None,
                "adequate": None,
                "cells_total": None,
                "cells_kept": None,
            })

    summary_path = output_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path}")


def build_models(cfg: dict):
    device = cfg.get("device", "cpu")
    imgsz = cfg.get("imgsz", 640)

    cluster_model = YOLOv5ClusterONNX(
        cfg["cluster_weights"],
        device=device,
        imgsz=imgsz,
    )

    cell_model = YOLOv5CellONNX(
        cfg["cell_weights"],
        device=device,
        imgsz=imgsz,
    )

    return cluster_model, cell_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline_config.json",
        help="Path to JSON config file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    input_dir = cfg["input_dir"]
    output_dir = cfg["output_dir"]

    cluster_model, cell_model = build_models(cfg)

    process_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        cluster_model=cluster_model,
        cell_model=cell_model,
        conf_cl=cfg.get("conf_cl", 0.30),
        conf_cell=cfg.get("conf_cell", 0.20),
        iou=cfg.get("iou", 0.40),
        mode=cfg.get("mode", "center"),
        iou_gate=cfg.get("iou_gate", 0.10),
        expand_px=cfg.get("expand_px", 10),
        keep_if_no_cluster=cfg.get("keep_if_no_cluster", False),
    )


if __name__ == "__main__":
    main()
