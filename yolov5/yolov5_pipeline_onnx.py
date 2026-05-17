import os
from pathlib import Path

import cv2
import numpy as np
import torch

from models.common import DetectMultiBackend
from utils.dataloaders import LoadImages
from utils.general import (
    check_img_size,
    non_max_suppression,
    scale_boxes,
    scale_segments,
)
from utils.segment.general import process_mask, process_mask_native, masks2segments
from utils.torch_utils import select_device, smart_inference_mode


class YOLOv5ClusterONNX:
    """
    YOLOv5 segmentation helper for cluster masks.
    Returns polygon coordinates in pixel space.
    """

    def __init__(self, weights, device="cpu", imgsz=640, half=False, dnn=False, data=None):
        self.device = select_device(device)
        self.model = DetectMultiBackend(weights, device=self.device, dnn=dnn, data=data, fp16=half)
        self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
        self.imgsz = check_img_size((imgsz, imgsz) if isinstance(imgsz, int) else imgsz, s=self.stride)
        self.model.warmup(imgsz=(1, 3, *self.imgsz))

    @smart_inference_mode()
    def infer(
        self,
        img_path,
        conf_thres=0.35,
        iou_thres=0.45,
        classes=None,
        agnostic_nms=False,
        max_det=1000,
        augment=False,
        retina_masks=False,
    ):
        dataset = LoadImages(img_path, img_size=self.imgsz, stride=self.stride, auto=self.pt)

        for path, im, im0s, vid_cap, s in dataset:
            im0 = im0s.copy()

            im = torch.from_numpy(im).to(self.model.device)
            im = im.half() if self.model.fp16 else im.float()
            im /= 255.0
            if im.ndim == 3:
                im = im[None]

            pred, proto = self.model(im, augment=augment, visualize=False)[:2]
            pred = non_max_suppression(
                pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det, nm=32
            )

            polys = []
            for i, det in enumerate(pred):
                if len(det):
                    if retina_masks:
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                        masks = process_mask_native(proto[i], det[:, 6:], det[:, :4], im0.shape[:2])
                        segs = masks2segments(masks)
                        polys = [np.asarray(x, dtype=np.int32) for x in segs]
                    else:
                        masks = process_mask(proto[i], det[:, 6:], det[:, :4], im.shape[2:], upsample=True)
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                        segs = masks2segments(masks)
                        polys = [
                            scale_segments(im.shape[2:], x, im0.shape, normalize=False).astype(np.int32)
                            for x in segs
                        ]

                return polys, im0


class YOLOv5CellONNX:
    """
    YOLOv5 detection helper for cell boxes.
    Returns xyxy boxes and confidences in pixel space.
    """

    def __init__(self, weights, device="cpu", imgsz=640, half=False, dnn=False, data=None):
        self.device = select_device(device)
        self.model = DetectMultiBackend(weights, device=self.device, dnn=dnn, data=data, fp16=half)
        self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
        self.imgsz = check_img_size((imgsz, imgsz) if isinstance(imgsz, int) else imgsz, s=self.stride)
        self.model.warmup(imgsz=(1, 3, *self.imgsz))

    @smart_inference_mode()
    def infer(
        self,
        img_path,
        conf_thres=0.35,
        iou_thres=0.45,
        classes=None,
        agnostic_nms=False,
        max_det=1000,
        augment=False,
    ):
        dataset = LoadImages(img_path, img_size=self.imgsz, stride=self.stride, auto=self.pt)

        for path, im, im0s, vid_cap, s in dataset:
            im0 = im0s.copy()

            im = torch.from_numpy(im).to(self.model.device)
            im = im.half() if self.model.fp16 else im.float()
            im /= 255.0
            if im.ndim == 3:
                im = im[None]

            pred = self.model(im, augment=augment, visualize=False)
            pred = non_max_suppression(
                pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det
            )

            boxes = np.empty((0, 4), dtype=float)
            confs = np.empty((0,), dtype=float)

            for det in pred:
                if len(det):
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                    boxes = det[:, :4].cpu().numpy()
                    confs = det[:, 4].cpu().numpy()

                return boxes, confs, im0


def infer_with_cluster_gate(
    img_path,
    cluster_model,
    cell_model,
    conf_cl=0.35,
    conf_cell=0.35,
    iou=0.45,
    mode="center",
    iou_gate=0.10,
    expand_px=0,
    save_path=None,
    keep_if_no_cluster=False,
):
    """
    Keep cells only if they fall inside cluster polygons.
    """

    polys, _ = cluster_model.infer(
        img_path,
        conf_thres=conf_cl,
        iou_thres=iou,
    )

    boxes, confs, im0 = cell_model.infer(
        img_path,
        conf_thres=conf_cell,
        iou_thres=iou,
    )

    keep_flags = []
    H, W = im0.shape[:2]

    if mode == "iou":
        mask = np.zeros((H, W), np.uint8)
        for poly in polys:
            cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
        if expand_px > 0:
            k = 2 * int(expand_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.dilate(mask, kernel)

    for (x1, y1, x2, y2) in boxes:
        if not len(polys):
            keep_flags.append(bool(keep_if_no_cluster))
            continue

        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5

        if mode == "center":
            d = max(
                cv2.pointPolygonTest(poly.astype(np.int32), (float(cx), float(cy)), True)
                for poly in polys
            )
            inside = (d >= -float(expand_px))
        else:
            boxm = np.zeros((H, W), np.uint8)
            cv2.rectangle(boxm, (int(x1), int(y1)), (int(x2), int(y2)), 1, -1)
            inter = np.logical_and(mask, boxm).sum()
            uni = np.logical_or(mask, boxm).sum() + 1e-9
            inside = (inter / uni) >= float(iou_gate)

        keep_flags.append(inside)

    keep_flags = np.array(keep_flags, dtype=bool)
    kept_boxes, kept_confs = boxes[keep_flags], confs[keep_flags]

    # ==========================================
    # ADEQUATE / INADEQUATE LOGIC
    # ==========================================
    cluster_cell_counts = []

    for poly in polys:
        count = 0
        poly_int = poly.astype(np.int32)

        for (x1, y1, x2, y2) in kept_boxes:
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5

            inside = cv2.pointPolygonTest(
                poly_int,
                (float(cx), float(cy)),
                False
            ) >= 0

            if inside:
                count += 1

        cluster_cell_counts.append(count)

    active_cluster_counts = [c for c in cluster_cell_counts if c > 0]
    good_clusters = sum(c >= 15 for c in active_cluster_counts)
    adequate = good_clusters >= 6

    # draw result
    CELL_COLOR = (0, 0, 180)
    CLUSTER_COLOR = (0, 255, 255)
    CELL_THICK = 2
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.5
    TXT_THICK = 1

    canvas = im0.copy()

    for poly in polys:
        cv2.polylines(canvas, [poly.astype(np.int32)], True, CLUSTER_COLOR, 2, cv2.LINE_AA)

    for (x1, y1, x2, y2), p in zip(kept_boxes.astype(int), kept_confs):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), CELL_COLOR, CELL_THICK, cv2.LINE_AA)
        label = f"cell {p:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, TXT_THICK)
        y_text = max(y1 - 4, th + 2)
        cv2.rectangle(canvas, (x1, y_text - th - 2), (x1 + tw + 2, y_text), CELL_COLOR, -1)
        cv2.putText(canvas, label, (x1 + 1, y_text - 2), FONT, FONT_SCALE, (255, 255, 255), TXT_THICK, cv2.LINE_AA)

    # draw adequacy label last so it stays visible
    status_font = cv2.FONT_HERSHEY_SIMPLEX
    status_scale = 1.2
    status_thick = 3

    if adequate:
        status_text = "ADEQUATE"
        status_color = (0, 255, 255)
    else:
        status_text = "INADEQUATE"
        status_color = (0, 0, 255)

    text_x = 20
    text_y = 50

    cv2.putText(canvas, status_text, (text_x, text_y), status_font, status_scale, (0, 0, 0), status_thick + 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (text_x, text_y), status_font, status_scale, status_color, status_thick, cv2.LINE_AA)

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(save_path, canvas)

    stats = {
        "clusters": len(polys),
        "active_clusters": len(active_cluster_counts),
        "good_clusters": int(good_clusters),
        "adequate": bool(adequate),
        "cells_total": int(len(boxes)),
        "cells_kept": int(len(kept_boxes)),
    }

    return kept_boxes, kept_confs, polys, canvas, stats