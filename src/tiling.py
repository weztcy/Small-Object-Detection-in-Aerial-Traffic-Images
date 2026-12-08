from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.ops import nms


def _sync_cuda(device: str | Any) -> None:
    if torch.cuda.is_available() and (device == "cuda" or str(device).startswith("cuda") or device == 0):
        torch.cuda.synchronize()


def generate_tile_windows(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """
    Generate deterministic (x1, y1, x2, y2) tile windows covering 100% of [0, width) x [0, height).
    If an edge tile would exceed image bounds, shift it back so it ends flush at width/height
    (if image is smaller than tile_size, window spans [0, min(dim, tile_size)] and will be padded).
    """
    stride = max(1, int(round(tile_size * (1.0 - overlap))))

    def _axis_starts(dim: int) -> list[int]:
        if dim <= tile_size:
            return [0]
        starts = list(range(0, dim - tile_size + 1, stride))
        if starts[-1] + tile_size < dim:
            starts.append(dim - tile_size)
        return sorted(set(starts))

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    windows: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        y2 = min(height, y1 + tile_size)
        for x1 in xs:
            x2 = min(width, x1 + tile_size)
            windows.append((x1, y1, x2, y2))
    return windows


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Read image using OpenCV BGR format, raising ValueError if invalid/corrupt."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Unable to decode image: {image_path}")
    return img


def predict_full_image(
    model: Any,
    img_bgr: np.ndarray,
    yolo_to_official: dict[int, int],
    imgsz: int = 640,
    conf: float = 0.25,
    nms_iou: float = 0.60,
    max_det: int = 500,
    device: str | int = "cpu",
    half: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run full-image YOLO inference and map boxes to original image coordinates."""
    h, w = img_bgr.shape[:2]
    _sync_cuda(device)
    t0 = time.perf_counter()

    results = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=nms_iou,
        max_det=max_det,
        device=device,
        half=half,
        verbose=False,
    )
    _sync_cuda(device)
    t1 = time.perf_counter()

    preds: list[dict[str, Any]] = []
    res = results[0]
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        clss = res.boxes.cls.detach().cpu().numpy().astype(int)
        for box, score, y_cls in zip(xyxy, confs, clss):
            x1 = float(max(0.0, min(float(w), box[0])))
            y1 = float(max(0.0, min(float(h), box[1])))
            x2 = float(max(0.0, min(float(w), box[2])))
            y2 = float(max(0.0, min(float(h), box[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            off_cid = yolo_to_official.get(int(y_cls))
            if off_cid is None:
                continue
            preds.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "score": float(score),
                "category": int(off_cid),
            })

    preds.sort(key=lambda d: d["score"], reverse=True)
    preds = preds[:max_det]
    t2 = time.perf_counter()

    timing = {
        "tiling_ms": 0.0,
        "forward_ms": (t1 - t0) * 1000.0,
        "merge_ms": (t2 - t1) * 1000.0,
        "total_ms": (t2 - t0) * 1000.0,
        "num_tiles": 1,
    }
    return preds, timing


def predict_tiled(
    model: Any,
    img_bgr: np.ndarray,
    yolo_to_official: dict[int, int],
    tile_size: int = 640,
    overlap: float = 0.20,
    imgsz: int = 640,
    conf: float = 0.25,
    tile_nms_iou: float = 0.60,
    merge_nms_iou: float = 0.50,
    max_det: int = 500,
    device: str | int = "cpu",
    half: bool = False,
    tile_batch_size: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """
    Run tiled YOLO inference covering 100% of image, map coordinates back to original space,
    and merge overlapping detections via global class-aware NMS.
    """
    h, w = img_bgr.shape[:2]
    _sync_cuda(device)
    t0 = time.perf_counter()

    windows = generate_tile_windows(w, h, tile_size=tile_size, overlap=overlap)
    tile_crops: list[np.ndarray] = []
    offsets: list[tuple[int, int]] = []

    for x1, y1, x2, y2 in windows:
        crop = img_bgr[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if ch < tile_size or cw < tile_size:
            # Pad right/bottom deterministically so offset stays (x1, y1)
            padded = np.full((tile_size, tile_size, 3), 114, dtype=np.uint8)
            padded[:ch, :cw] = crop
            crop = padded
        tile_crops.append(crop)
        offsets.append((x1, y1))

    t1 = time.perf_counter()

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_clss: list[np.ndarray] = []

    for start_idx in range(0, len(tile_crops), tile_batch_size):
        batch_crops = tile_crops[start_idx : start_idx + tile_batch_size]
        batch_offsets = offsets[start_idx : start_idx + tile_batch_size]
        results = model.predict(
            source=batch_crops,
            imgsz=imgsz,
            conf=conf,
            iou=tile_nms_iou,
            max_det=max_det,
            device=device,
            half=half,
            verbose=False,
        )
        for res, (ox, oy) in zip(results, batch_offsets):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.detach().cpu().numpy().copy()
            xyxy[:, [0, 2]] += float(ox)
            xyxy[:, [1, 3]] += float(oy)
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int)
            all_boxes.append(xyxy)
            all_scores.append(confs)
            all_clss.append(clss)

    _sync_cuda(device)
    t2 = time.perf_counter()

    preds: list[dict[str, Any]] = []
    if all_boxes:
        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        clss_cat = np.concatenate(all_clss, axis=0)

        # Clip to original image bounds
        boxes_cat[:, [0, 2]] = np.clip(boxes_cat[:, [0, 2]], 0.0, float(w))
        boxes_cat[:, [1, 3]] = np.clip(boxes_cat[:, [1, 3]], 0.0, float(h))
        valid_mask = (boxes_cat[:, 2] > boxes_cat[:, 0]) & (boxes_cat[:, 3] > boxes_cat[:, 1])
        boxes_cat = boxes_cat[valid_mask]
        scores_cat = scores_cat[valid_mask]
        clss_cat = clss_cat[valid_mask]

        if len(boxes_cat) > 0:
            t_boxes = torch.from_numpy(boxes_cat).float()
            t_scores = torch.from_numpy(scores_cat).float()
            t_clss = torch.from_numpy(clss_cat).long()

            # Class-aware global NMS via coordinate offset trick
            max_coord = max(float(w), float(h), 1.0) + 100.0
            offset_boxes = t_boxes + (t_clss.unsqueeze(1).float() * max_coord)
            keep_idx = nms(offset_boxes, t_scores, float(merge_nms_iou))
            keep_idx = keep_idx[:max_det].numpy()

            for idx in keep_idx:
                y_cls = int(clss_cat[idx])
                off_cid = yolo_to_official.get(y_cls)
                if off_cid is None:
                    continue
                b = boxes_cat[idx]
                preds.append({
                    "x1": float(b[0]),
                    "y1": float(b[1]),
                    "x2": float(b[2]),
                    "y2": float(b[3]),
                    "score": float(scores_cat[idx]),
                    "category": int(off_cid),
                })

    preds.sort(key=lambda d: d["score"], reverse=True)
    t3 = time.perf_counter()

    timing = {
        "tiling_ms": (t1 - t0) * 1000.0,
        "forward_ms": (t2 - t1) * 1000.0,
        "merge_ms": (t3 - t2) * 1000.0,
        "total_ms": (t3 - t0) * 1000.0,
        "num_tiles": len(windows),
    }
    return preds, timing
