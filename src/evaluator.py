from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a[:, None, :]  # (N, 1, 4)
    b = boxes_b[None, :, :]  # (1, M, 4)
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0)


def compute_iof_matrix(boxes_det: np.ndarray, boxes_ignore: np.ndarray) -> np.ndarray:
    """Compute Intersection-over-Foreground (det box area) between detections and ignored regions."""
    if len(boxes_det) == 0 or len(boxes_ignore) == 0:
        return np.zeros((len(boxes_det), len(boxes_ignore)), dtype=np.float64)

    a = boxes_det[:, None, :]
    b = boxes_ignore[None, :, :]
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    det_area = np.maximum(0.0, boxes_det[:, 2] - boxes_det[:, 0]) * np.maximum(0.0, boxes_det[:, 3] - boxes_det[:, 1])
    return np.where(det_area[:, None] > 0.0, inter_area / np.maximum(det_area[:, None], 1e-12), 0.0)


def compute_all_point_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """All-point interpolated AP (VisDrone / VOC2010+ standard)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_visdrone(
    gt_records: list[dict[str, Any]],
    predictions_by_image: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    iou_thresholds: list[float] | None = None,
    ignore_iof_thr: float = 0.50,
    max_det_per_image: int = 500,
    operating_conf: float = 0.25,
    operating_iou: float = 0.50,
) -> dict[str, Any]:
    """
    Evaluate predictions against VisDrone GT records with ignored regions and slice recall.

    predictions_by_image maps image_id -> list of dicts with keys:
      x1, y1, x2, y2, score, category (official class id 1..10)
    """
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]

    # Cap per-image predictions globally by score descending
    capped_preds: dict[str, list[dict[str, Any]]] = {}
    for rec in gt_records:
        img_id = rec["image_id"]
        preds = list(predictions_by_image.get(img_id, []))
        preds.sort(key=lambda d: float(d["score"]), reverse=True)
        capped_preds[img_id] = preds[:max_det_per_image]

    # Pre-index GT and ignored regions per image
    gt_by_img_cls: dict[tuple[str, int], np.ndarray] = {}
    ign_by_img: dict[str, np.ndarray] = {}
    gt_counts_by_cls: dict[int, int] = defaultdict(int)

    for rec in gt_records:
        img_id = rec["image_id"]
        ign_list = rec.get("ignored_regions", [])
        if ign_list:
            ign_by_img[img_id] = np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in ign_list], dtype=np.float64)
        else:
            ign_by_img[img_id] = np.zeros((0, 4), dtype=np.float64)

        by_c: dict[int, list[list[float]]] = defaultdict(list)
        for b in rec.get("valid_boxes", []):
            cid = int(b["category"])
            by_c[cid].append([b["x1"], b["y1"], b["x2"], b["y2"]])
            gt_counts_by_cls[cid] += 1

        for cid, box_list in by_c.items():
            gt_by_img_cls[(img_id, cid)] = np.array(box_list, dtype=np.float64)

    # Index predictions per class across images
    preds_by_cls: dict[int, list[tuple[str, float, np.ndarray]]] = defaultdict(list)
    for rec in gt_records:
        img_id = rec["image_id"]
        for p in capped_preds[img_id]:
            cid = int(p["category"])
            box = np.array([p["x1"], p["y1"], p["x2"], p["y2"]], dtype=np.float64)
            preds_by_cls[cid].append((img_id, float(p["score"]), box))

    # Precompute IoU & IoF per (img_id, cid) once across IoU thresholds for speed
    per_class_metrics: dict[str, Any] = {}
    ap_all_classes: list[float] = []
    ap50_all_classes: list[float] = []

    for cid in sorted(class_names.keys()):
        cname = class_names[cid]
        n_gt = gt_counts_by_cls.get(cid, 0)
        cls_preds = sorted(preds_by_cls.get(cid, []), key=lambda x: x[1], reverse=True)

        if n_gt == 0:
            per_class_metrics[cname] = {
                "category_id": cid,
                "gt_count": 0,
                "pred_count": len(cls_preds),
                "ap_50_95": None,
                "ap_50": None,
            }
            continue

        if len(cls_preds) == 0:
            per_class_metrics[cname] = {
                "category_id": cid,
                "gt_count": n_gt,
                "pred_count": 0,
                "ap_50_95": 0.0,
                "ap_50": 0.0,
            }
            ap_all_classes.append(0.0)
            ap50_all_classes.append(0.0)
            continue

        # Group predictions by image to vectorize IoU/IoF matrices
        img_pred_indices: dict[str, list[int]] = defaultdict(list)
        for idx, (img_id, _, _) in enumerate(cls_preds):
            img_pred_indices[img_id].append(idx)

        # Cache per-image IoU and max_IoF
        img_ious: dict[str, np.ndarray] = {}
        img_ign_flag: dict[str, np.ndarray] = {}
        for img_id, p_idxs in img_pred_indices.items():
            p_boxes = np.stack([cls_preds[i][2] for i in p_idxs], axis=0)
            gt_boxes = gt_by_img_cls.get((img_id, cid), np.zeros((0, 4), dtype=np.float64))
            img_ious[img_id] = compute_iou_matrix(p_boxes, gt_boxes)

            ign_boxes = ign_by_img[img_id]
            if len(ign_boxes) > 0:
                iof = compute_iof_matrix(p_boxes, ign_boxes)
                img_ign_flag[img_id] = np.max(iof, axis=1) >= ignore_iof_thr
            else:
                img_ign_flag[img_id] = np.zeros(len(p_idxs), dtype=bool)

        aps_by_thr: list[float] = []
        ap50_val = 0.0
        n_preds = len(cls_preds)

        for thr in iou_thresholds:
            tp = np.zeros(n_preds, dtype=np.float64)
            fp = np.zeros(n_preds, dtype=np.float64)
            matched_gt: dict[str, np.ndarray] = {
                img_id: np.zeros(gt_by_img_cls[(img_id, cid)].shape[0], dtype=bool)
                for img_id in img_pred_indices
                if (img_id, cid) in gt_by_img_cls
            }
            local_pos_counter: dict[str, int] = defaultdict(int)

            for g_idx, (img_id, _, _) in enumerate(cls_preds):
                l_idx = local_pos_counter[img_id]
                local_pos_counter[img_id] += 1

                iou_mat = img_ious[img_id]
                if iou_mat.shape[1] > 0:
                    row_ious = iou_mat[l_idx]
                    best_gt = int(np.argmax(row_ious))
                    best_iou = float(row_ious[best_gt])
                    if best_iou >= thr and not matched_gt[img_id][best_gt]:
                        matched_gt[img_id][best_gt] = True
                        tp[g_idx] = 1.0
                        continue

                # Check ignored region overlap
                if img_ign_flag[img_id][l_idx]:
                    # Ignored detection: neither TP nor FP
                    continue
                fp[g_idx] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / float(n_gt)
            denom = tp_cum + fp_cum
            prec = np.where(denom > 0.0, tp_cum / np.maximum(denom, 1e-12), 0.0)
            ap = compute_all_point_ap(rec, prec)
            aps_by_thr.append(ap)
            if abs(thr - 0.50) < 1e-6:
                ap50_val = ap

        mean_ap_cls = float(np.mean(aps_by_thr))
        per_class_metrics[cname] = {
            "category_id": cid,
            "gt_count": n_gt,
            "pred_count": len(cls_preds),
            "ap_50_95": round(mean_ap_cls, 6),
            "ap_50": round(ap50_val, 6),
        }
        ap_all_classes.append(mean_ap_cls)
        ap50_all_classes.append(ap50_val)

    overall_ap = float(np.mean(ap_all_classes)) if ap_all_classes else None
    overall_ap50 = float(np.mean(ap50_all_classes)) if ap50_all_classes else None

    # Operating-point 1-to-1 per-class recall across slices
    slice_summary = compute_slice_recall(
        gt_records=gt_records,
        capped_preds=capped_preds,
        class_names=class_names,
        operating_conf=operating_conf,
        operating_iou=operating_iou,
        ignore_iof_thr=ignore_iof_thr,
    )

    return {
        "evaluator": "visdrone_det_compatible",
        "ap_50_95": round(overall_ap, 6) if overall_ap is not None else None,
        "ap_50": round(overall_ap50, 6) if overall_ap50 is not None else None,
        "total_gt": int(sum(gt_counts_by_cls.values())),
        "total_images": len(gt_records),
        "max_det_per_image": max_det_per_image,
        "operating_point": {
            "conf": operating_conf,
            "iou": operating_iou,
        },
        "per_class": per_class_metrics,
        "slices": slice_summary,
    }


def compute_slice_recall(
    gt_records: list[dict[str, Any]],
    capped_preds: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    operating_conf: float = 0.25,
    operating_iou: float = 0.50,
    ignore_iof_thr: float = 0.50,
) -> dict[str, Any]:
    """Match predictions 1-to-1 per class at operating point and aggregate recall by object size & occlusion."""
    slice_keys = [
        "overall",
        "small",
        "non_small",
        "occlusion_0_no",
        "occlusion_1_partial",
        "occlusion_2_heavy",
    ]
    support = {k: 0 for k in slice_keys}
    matched = {k: 0 for k in slice_keys}
    tp_total = 0
    fp_total = 0
    ignored_pred_total = 0

    for rec in gt_records:
        img_id = rec["image_id"]
        op_preds = [p for p in capped_preds.get(img_id, []) if float(p["score"]) >= operating_conf]
        op_preds.sort(key=lambda d: float(d["score"]), reverse=True)

        ign_list = rec.get("ignored_regions", [])
        ign_arr = (
            np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in ign_list], dtype=np.float64)
            if ign_list
            else np.zeros((0, 4), dtype=np.float64)
        )

        # Group GT & preds by class
        gt_by_c: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for b in rec.get("valid_boxes", []):
            gt_by_c[int(b["category"])].append(b)

        pred_by_c: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for p in op_preds:
            pred_by_c[int(p["category"])].append(p)

        all_cids = set(gt_by_c.keys()) | set(pred_by_c.keys())
        for cid in all_cids:
            if cid not in class_names:
                continue
            gt_list = gt_by_c.get(cid, [])
            p_list = pred_by_c.get(cid, [])

            gt_matched_flags = [False] * len(gt_list)
            if gt_list and p_list:
                gt_arr = np.array([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in gt_list], dtype=np.float64)
                p_arr = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in p_list], dtype=np.float64)
                iou_mat = compute_iou_matrix(p_arr, gt_arr)
                iof_mat = compute_iof_matrix(p_arr, ign_arr) if len(ign_arr) > 0 else None

                for pi in range(len(p_list)):
                    best_gt = int(np.argmax(iou_mat[pi]))
                    best_iou = float(iou_mat[pi, best_gt])
                    if best_iou >= operating_iou and not gt_matched_flags[best_gt]:
                        gt_matched_flags[best_gt] = True
                        tp_total += 1
                    elif iof_mat is not None and float(np.max(iof_mat[pi])) >= ignore_iof_thr:
                        ignored_pred_total += 1
                    else:
                        fp_total += 1
            elif p_list:
                p_arr = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in p_list], dtype=np.float64)
                iof_mat = compute_iof_matrix(p_arr, ign_arr) if len(ign_arr) > 0 else None
                for pi in range(len(p_list)):
                    if iof_mat is not None and float(np.max(iof_mat[pi])) >= ignore_iof_thr:
                        ignored_pred_total += 1
                    else:
                        fp_total += 1

            for gi, g in enumerate(gt_list):
                is_hit = gt_matched_flags[gi]
                is_small = bool(g["is_small"])
                occ = int(g["occlusion"])

                tags = ["overall", "small" if is_small else "non_small"]
                if occ == 0:
                    tags.append("occlusion_0_no")
                elif occ == 1:
                    tags.append("occlusion_1_partial")
                elif occ == 2:
                    tags.append("occlusion_2_heavy")

                for t in tags:
                    support[t] += 1
                    if is_hit:
                        matched[t] += 1

    out: dict[str, Any] = {}
    for k in slice_keys:
        sup = support[k]
        mat = matched[k]
        out[k] = {
            "gt_support": sup,
            "matched": mat,
            "recall": round(mat / sup, 6) if sup > 0 else None,
        }
    out["operating_counts"] = {
        "tp": tp_total,
        "fp": fp_total,
        "ignored_preds": ignored_pred_total,
        "precision": round(tp_total / (tp_total + fp_total), 6) if (tp_total + fp_total) > 0 else None,
    }
    return out
