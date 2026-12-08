from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from .data_audit import IMAGE_EXTS, parse_visdrone_annotation_file
from .evaluator import compute_iou_matrix, evaluate_visdrone
from .tiling import load_image_bgr, predict_full_image, predict_tiled
from .utils import (
    ensure_dir,
    get_system_inventory,
    get_visdrone_class_maps,
    read_json,
    resolve_path,
    set_seed,
    sha256_file,
    write_json,
)


def _select_device() -> str | int:
    return 0 if torch.cuda.is_available() else "cpu"


def _resolve_dataset_yaml(prepared_dir: Path, out_yaml: Path, train_list: list[str] | None = None, val_list: list[str] | None = None) -> Path:
    """Create an Ultralytics dataset YAML with absolute paths so training works from any cwd."""
    base_yaml = yaml.safe_load((prepared_dir / "dataset.yaml").read_text(encoding="utf-8"))
    if train_list is not None and val_list is not None:
        train_txt = out_yaml.parent / "smoke_train.txt"
        val_txt = out_yaml.parent / "smoke_val.txt"
        train_txt.write_text("\n".join(train_list) + "\n", encoding="utf-8")
        val_txt.write_text("\n".join(val_list) + "\n", encoding="utf-8")
        resolved = {
            "path": str(prepared_dir.resolve()),
            "train": str(train_txt.resolve()),
            "val": str(val_txt.resolve()),
            "names": base_yaml["names"],
        }
    else:
        resolved = {
            "path": str(prepared_dir.resolve()),
            "train": base_yaml["train"],
            "val": base_yaml["val"],
            "test": base_yaml.get("test", "images/test-dev"),
            "names": base_yaml["names"],
        }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)
    return out_yaml


def run_selftest(config: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    """Run project-specific conversion and evaluator sanity tests (Section 4)."""
    prepared_dir = resolve_path(config["artifacts"]["prepared_dir"], root_dir)
    data_dir = resolve_path(config["artifacts"]["data_dir"], root_dir)
    gt_records = read_json(prepared_dir / "gt_records.json")
    official_names, official_to_yolo, yolo_to_official = get_visdrone_class_maps(config)

    # 1. Conversion test: find val image with valid targets, ignored regions, and edge box
    val_recs = gt_records["val"]
    chosen = None
    for r in val_recs:
        has_ign = len(r["ignored_regions"]) > 0
        has_edge = any(
            b["x1"] <= 2 or b["y1"] <= 2 or b["x2"] >= r["width"] - 2 or b["y2"] >= r["height"] - 2
            for b in r["valid_boxes"]
        )
        if has_ign and has_edge and len(r["valid_boxes"]) >= 3:
            chosen = r
            break
    if chosen is None:
        chosen = next(r for r in val_recs if len(r["ignored_regions"]) > 0 and len(r["valid_boxes"]) > 0)

    ann_path = resolve_path(config["data"]["splits"]["val"]["annotations"], root_dir) / f"{chosen['stem']}.txt"
    valid_t, eval_meta, _ = parse_visdrone_annotation_file(
        ann_path=ann_path,
        img_w=chosen["width"],
        img_h=chosen["height"],
        sample_id=chosen["image_id"],
        split_name="val",
        valid_target_ids=set(official_names.keys()),
    )
    yolo_lbl_lines = resolve_path(chosen["yolo_label_path"], root_dir).read_text(encoding="utf-8").strip().splitlines()
    assert len(yolo_lbl_lines) == len(valid_t) == len(chosen["valid_boxes"]), "Label count mismatch after conversion"

    # Check round-trip pixel reconstruction for every box
    max_coord_err = 0.0
    for line, orig in zip(yolo_lbl_lines, chosen["valid_boxes"]):
        cls_i, xc, yc, bw, bh = [float(x) for x in line.split()]
        assert yolo_to_official[int(cls_i)] == orig["category"], "Class mapping mismatch"
        rx1 = (xc - bw / 2.0) * chosen["width"]
        ry1 = (yc - bh / 2.0) * chosen["height"]
        rx2 = (xc + bw / 2.0) * chosen["width"]
        ry2 = (yc + bh / 2.0) * chosen["height"]
        err = max(abs(rx1 - orig["x1"]), abs(ry1 - orig["y1"]), abs(rx2 - orig["x2"]), abs(ry2 - orig["y2"]))
        max_coord_err = max(max_coord_err, err)
    assert max_coord_err < 0.5, f"Round-trip coordinate error too high: {max_coord_err}"

    # 2. Evaluator test: valid target, prediction inside ignored region, duplicate predictions
    synth_gt = [
        {
            "image_id": "synth_01",
            "width": 1000,
            "height": 1000,
            "valid_boxes": [
                {"x1": 100, "y1": 100, "x2": 150, "y2": 150, "area": 2500, "category": 4, "is_small": False, "occlusion": 0, "truncation": 0},
                {"x1": 200, "y1": 200, "x2": 220, "y2": 220, "area": 400, "category": 1, "is_small": True, "occlusion": 1, "truncation": 0},
            ],
            "ignored_regions": [
                {"x1": 500, "y1": 500, "x2": 700, "y2": 700},
            ],
        }
    ]
    synth_preds = {
        "synth_01": [
            {"x1": 100, "y1": 100, "x2": 150, "y2": 150, "score": 0.95, "category": 4},  # TP car
            {"x1": 102, "y1": 102, "x2": 148, "y2": 148, "score": 0.80, "category": 4},  # Duplicate FP car
            {"x1": 520, "y1": 520, "x2": 600, "y2": 600, "score": 0.90, "category": 4},  # Inside ignored region -> ignored
            {"x1": 200, "y1": 200, "x2": 220, "y2": 220, "score": 0.85, "category": 1},  # TP small pedestrian
        ]
    }
    synth_eval = evaluate_visdrone(
        gt_records=synth_gt,
        predictions_by_image=synth_preds,
        class_names={1: "pedestrian", 4: "car"},
        operating_conf=0.25,
        operating_iou=0.50,
    )
    assert synth_eval["slices"]["operating_counts"]["ignored_preds"] == 1, "Ignored region prediction was not ignored"
    assert synth_eval["slices"]["operating_counts"]["fp"] == 1, "Duplicate prediction was not counted as FP"
    assert synth_eval["slices"]["operating_counts"]["tp"] == 2, "Valid TP count mismatch"
    assert synth_eval["slices"]["small"]["recall"] == 1.0
    assert synth_eval["slices"]["occlusion_1_partial"]["recall"] == 1.0

    report = {
        "conversion_test": {
            "passed": True,
            "tested_image_id": chosen["image_id"],
            "valid_boxes": len(valid_t),
            "ignored_regions": len(chosen["ignored_regions"]),
            "max_roundtrip_coord_error_px": round(max_coord_err, 6),
        },
        "evaluator_test": {
            "passed": True,
            "tp": synth_eval["slices"]["operating_counts"]["tp"],
            "fp": synth_eval["slices"]["operating_counts"]["fp"],
            "ignored_preds": synth_eval["slices"]["operating_counts"]["ignored_preds"],
            "car_ap_50": synth_eval["per_class"]["car"]["ap_50"],
            "pedestrian_ap_50": synth_eval["per_class"]["pedestrian"]["ap_50"],
        },
    }
    write_json(data_dir / "selftest_report.json", report)
    return report


def run_train(
    config: dict[str, Any],
    root_dir: Path,
    experiment: str,
    run_id: str,
    smoke_test: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Train baseline YOLO detector (smoke test or full training) with full provenance logging."""
    seed = int(config["project"]["seed"])
    set_seed(seed)

    exp_cfg = config["experiments"][experiment]
    prepared_dir = resolve_path(config["artifacts"]["prepared_dir"], root_dir)
    runs_dir = ensure_dir(resolve_path(config["artifacts"]["runs_dir"], root_dir))
    splits_meta = read_json(resolve_path(config["artifacts"]["data_dir"], root_dir) / "splits_meta.json")
    splits_csv = resolve_path(splits_meta["splits_csv_path"], root_dir)
    current_splits_sha = sha256_file(splits_csv)
    if current_splits_sha != splits_meta["splits_csv_sha256"]:
        raise RuntimeError("splits.csv SHA-256 mismatch against splits_meta.json; re-run prepare first.")

    run_dir = ensure_dir(runs_dir / run_id)
    device = _select_device()

    if smoke_test:
        gt_records = read_json(prepared_dir / "gt_records.json")
        n_tr = int(exp_cfg.get("smoke_train_limit", 32))
        n_va = int(exp_cfg.get("smoke_val_limit", 16))
        import os as _os
        train_imgs = [_os.path.abspath(resolve_path(r["prepared_image_path"], root_dir)) for r in gt_records["train"][:n_tr]]
        val_imgs = [_os.path.abspath(resolve_path(r["prepared_image_path"], root_dir)) for r in gt_records["val"][:n_va]]
        data_yaml = _resolve_dataset_yaml(prepared_dir, run_dir / "smoke_dataset.yaml", train_imgs, val_imgs)
        epochs = int(exp_cfg.get("smoke_epochs", 2))
    else:
        data_yaml = _resolve_dataset_yaml(prepared_dir, run_dir / "resolved_dataset.yaml")
        epochs = int(exp_cfg["epochs"])

    # Determine starting weights
    last_ckpt = run_dir / "weights" / "last.pt"
    if resume and last_ckpt.exists():
        weights_arg = str(last_ckpt)
    else:
        weights_arg = str(exp_cfg["weights"])

    model = YOLO(weights_arg)
    start_ts = datetime.now(timezone.utc).isoformat()
    train_t0 = time.perf_counter()

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=int(exp_cfg["imgsz"]),
        batch=int(exp_cfg["batch"]),
        optimizer=str(exp_cfg["optimizer"]),
        lr0=float(exp_cfg["lr0"]),
        lrf=float(exp_cfg["lrf"]),
        weight_decay=float(exp_cfg["weight_decay"]),
        patience=int(exp_cfg["patience"]),
        workers=int(exp_cfg["workers"]),
        amp=bool(exp_cfg["amp"]),
        seed=seed,
        deterministic=True,
        device=device,
        project=str(runs_dir.resolve()),
        name=run_id,
        exist_ok=True,
        resume=bool(resume and last_ckpt.exists()),
        mosaic=float(exp_cfg["mosaic"]),
        mixup=float(exp_cfg["mixup"]),
        fliplr=float(exp_cfg["fliplr"]),
        degrees=float(exp_cfg["degrees"]),
        translate=float(exp_cfg["translate"]),
        scale=float(exp_cfg["scale"]),
        hsv_h=float(exp_cfg["hsv_h"]),
        hsv_s=float(exp_cfg["hsv_s"]),
        hsv_v=float(exp_cfg["hsv_v"]),
        plots=True,
        save=True,
    )
    elapsed_sec = time.perf_counter() - train_t0
    end_ts = datetime.now(timezone.utc).isoformat()

    best_ckpt = run_dir / "weights" / "best.pt"
    if not best_ckpt.exists():
        best_ckpt = last_ckpt

    results_csv = run_dir / "results.csv"
    df_res = pd.read_csv(results_csv)
    df_res.columns = [c.strip() for c in df_res.columns]

    smoke_verification: dict[str, Any] = {}
    if smoke_test:
        # Fresh subprocess reload + tensor/label check + original-size overlay
        gt_records = read_json(prepared_dir / "gt_records.json")
        sample_rec = gt_records["val"][0]
        sample_img = resolve_path(sample_rec["image_path"], root_dir)
        overlay_out = run_dir / "smoke_overlay.png"
        check_script = "\n".join([
            "import json, cv2, torch",
            "from ultralytics import YOLO",
            f"m = YOLO({str(best_ckpt.resolve())!r})",
            f"img = cv2.imread({str(sample_img.resolve())!r})",
            f"res = m.predict(source=img, imgsz={int(exp_cfg['imgsz'])}, conf=0.05, device={device!r}, verbose=False)[0]",
            "xyxy = res.boxes.xyxy.detach().cpu().numpy()",
            "clss = res.boxes.cls.detach().cpu().numpy().astype(int)",
            "confs = res.boxes.conf.detach().cpu().numpy()",
            "h, w = img.shape[:2]",
            "assert xyxy.ndim == 2 and xyxy.shape[1] == 4",
            "assert all(0 <= c < 10 for c in clss)",
            "vis = img.copy()",
            "for b in xyxy:",
            "    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (14, 165, 233), 2)",
            f"cv2.imwrite({str(overlay_out.resolve())!r}, vis)",
            "print(json.dumps({'orig_shape': [h, w], 'num_boxes': int(len(xyxy)), 'xyxy_shape': list(xyxy.shape), 'classes': sorted(set(map(int, clss)))}))",
        ])
        proc = subprocess.run([sys.executable, "-c", check_script], capture_output=True, text=True, check=True)
        smoke_verification = json.loads(proc.stdout.strip().splitlines()[-1])
        smoke_verification["fresh_process_reload"] = True
        smoke_verification["overlay_path"] = overlay_out.relative_to(root_dir).as_posix()
        losses_finite = bool(np.isfinite(df_res[["train/box_loss", "train/cls_loss"]].values).all())
        smoke_verification["losses_finite"] = losses_finite

    run_summary = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "seed": seed,
        "splits_csv_sha256": current_splits_sha,
        "weights_initial": exp_cfg["weights"],
        "weights_source": exp_cfg["weights_source"],
        "effective_config": exp_cfg,
        "device": str(device),
        "system_inventory": get_system_inventory(root_dir),
        "started_at_utc": start_ts,
        "finished_at_utc": end_ts,
        "duration_sec": round(elapsed_sec, 2),
        "epochs_completed": int(len(df_res)),
        "best_checkpoint_path": best_ckpt.relative_to(root_dir).as_posix(),
        "best_checkpoint_sha256": sha256_file(best_ckpt),
        "last_checkpoint_path": last_ckpt.relative_to(root_dir).as_posix() if last_ckpt.exists() else None,
        "last_checkpoint_sha256": sha256_file(last_ckpt) if last_ckpt.exists() else None,
        "smoke_verification": smoke_verification if smoke_test else None,
    }
    write_json(run_dir / "run_summary.json", run_summary)
    return run_summary


def _run_inference_over_split(
    model: YOLO,
    gt_records_split: list[dict[str, Any]],
    root_dir: Path,
    mode_cfg: dict[str, Any],
    is_tiled: bool,
    yolo_to_official: dict[int, int],
    conf_eval: float,
    device: str | int,
) -> dict[str, list[dict[str, Any]]]:
    """Run inference over all images in a split at conf_eval for AP + slice evaluation."""
    preds_by_img: dict[str, list[dict[str, Any]]] = {}
    for rec in gt_records_split:
        img_path = resolve_path(rec["image_path"], root_dir)
        img_bgr = load_image_bgr(img_path)
        if is_tiled:
            preds, _ = predict_tiled(
                model=model,
                img_bgr=img_bgr,
                yolo_to_official=yolo_to_official,
                tile_size=int(mode_cfg["tile_size"]),
                overlap=float(mode_cfg["overlap"]),
                imgsz=int(mode_cfg["imgsz"]),
                conf=conf_eval,
                tile_nms_iou=float(mode_cfg["tile_nms_iou"]),
                merge_nms_iou=float(mode_cfg["merge_nms_iou"]),
                max_det=int(mode_cfg["max_det"]),
                device=device,
                half=False,
            )
        else:
            preds, _ = predict_full_image(
                model=model,
                img_bgr=img_bgr,
                yolo_to_official=yolo_to_official,
                imgsz=int(mode_cfg["imgsz"]),
                conf=conf_eval,
                nms_iou=float(mode_cfg["nms_iou"]),
                max_det=int(mode_cfg["max_det"]),
                device=device,
                half=False,
            )
        preds_by_img[rec["image_id"]] = preds
    return preds_by_img


def _benchmark_latency(
    model: YOLO,
    gt_records_split: list[dict[str, Any]],
    root_dir: Path,
    modes: list[tuple[str, dict[str, Any], bool]],
    yolo_to_official: dict[int, int],
    device: str | int,
    warmup_n: int = 5,
    bench_n: int = 100,
    half: bool = False,
) -> dict[str, Any]:
    """Measure per-image latency on identical warm-up + image sequence + precision."""
    sample_recs = gt_records_split[: min(len(gt_records_split), bench_n)]
    warmup_recs = gt_records_split[: min(len(gt_records_split), warmup_n)]
    preloaded_warmup = [load_image_bgr(resolve_path(r["image_path"], root_dir)) for r in warmup_recs]
    preloaded_bench = [load_image_bgr(resolve_path(r["image_path"], root_dir)) for r in sample_recs]

    inv = get_system_inventory(root_dir)
    dev_name = inv.get("gpu_name") or f"CPU ({inv.get('os')})"
    results: dict[str, Any] = {
        "device": str(device),
        "device_name": dev_name,
        "precision": "FP16" if half else "FP32",
        "warmup_images": len(preloaded_warmup),
        "benchmark_images": len(preloaded_bench),
        "benchmark_image_ids": [r["image_id"] for r in sample_recs],
        "modes": {},
    }

    for mode_name, mode_cfg, is_tiled in modes:
        conf_op = float(mode_cfg["conf_op"])
        # Warmup
        for img_bgr in preloaded_warmup:
            if is_tiled:
                predict_tiled(
                    model, img_bgr, yolo_to_official,
                    tile_size=int(mode_cfg["tile_size"]), overlap=float(mode_cfg["overlap"]),
                    imgsz=int(mode_cfg["imgsz"]), conf=conf_op,
                    tile_nms_iou=float(mode_cfg["tile_nms_iou"]), merge_nms_iou=float(mode_cfg["merge_nms_iou"]),
                    max_det=int(mode_cfg["max_det"]), device=device, half=half,
                )
            else:
                predict_full_image(
                    model, img_bgr, yolo_to_official,
                    imgsz=int(mode_cfg["imgsz"]), conf=conf_op,
                    nms_iou=float(mode_cfg["nms_iou"]), max_det=int(mode_cfg["max_det"]),
                    device=device, half=half,
                )

        totals, tilings, fwds, merges, tiles_cnt = [], [], [], [], []
        for img_bgr in preloaded_bench:
            if is_tiled:
                _, tm = predict_tiled(
                    model, img_bgr, yolo_to_official,
                    tile_size=int(mode_cfg["tile_size"]), overlap=float(mode_cfg["overlap"]),
                    imgsz=int(mode_cfg["imgsz"]), conf=conf_op,
                    tile_nms_iou=float(mode_cfg["tile_nms_iou"]), merge_nms_iou=float(mode_cfg["merge_nms_iou"]),
                    max_det=int(mode_cfg["max_det"]), device=device, half=half,
                )
            else:
                _, tm = predict_full_image(
                    model, img_bgr, yolo_to_official,
                    imgsz=int(mode_cfg["imgsz"]), conf=conf_op,
                    nms_iou=float(mode_cfg["nms_iou"]), max_det=int(mode_cfg["max_det"]),
                    device=device, half=half,
                )
            totals.append(round(tm["total_ms"], 3))
            tilings.append(tm["tiling_ms"])
            fwds.append(tm["forward_ms"])
            merges.append(tm["merge_ms"])
            tiles_cnt.append(tm["num_tiles"])

        arr = np.array(totals, dtype=np.float64)
        results["modes"][mode_name] = {
            "median_ms": round(float(np.median(arr)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
            "min_ms": round(float(np.min(arr)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "mean_tiling_ms": round(float(np.mean(tilings)), 3),
            "mean_forward_ms": round(float(np.mean(fwds)), 3),
            "mean_merge_ms": round(float(np.mean(merges)), 3),
            "mean_num_tiles": round(float(np.mean(tiles_cnt)), 2),
            "per_image_total_ms": totals,
        }
    return results


def _save_eval_tables(out_dir: Path, metrics: dict[str, Any], preds_by_img: dict[str, list[dict[str, Any]]], run_id: str, ckpt_path: str) -> None:
    ensure_dir(out_dir)
    payload = {"run_id": run_id, "checkpoint_path": ckpt_path, **metrics}
    write_json(out_dir / "metrics.json", payload)

    # per_class.csv
    with open(out_dir / "per_class.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["class_name", "category_id", "gt_count", "pred_count", "ap_50_95", "ap_50"])
        w.writeheader()
        for cname, info in metrics["per_class"].items():
            w.writerow({"class_name": cname, **info})

    # slices.csv
    with open(out_dir / "slices.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["slice", "gt_support", "matched", "recall"])
        w.writeheader()
        for sname, info in metrics["slices"].items():
            if sname == "operating_counts":
                continue
            w.writerow({"slice": sname, **info})

    write_json(out_dir / "predictions.json", preds_by_img, indent=None)


def _analyze_errors_and_select_examples(
    gt_records_split: list[dict[str, Any]],
    full_preds: dict[str, list[dict[str, Any]]],
    tiled_preds: dict[str, list[dict[str, Any]]],
    class_names: dict[int, str],
    conf_op: float,
    root_dir: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Perform error analysis and pick representative success/failure aerial examples."""
    per_img_stats: list[dict[str, Any]] = []
    confusion_pairs: Counter[str] = Counter()
    small_fn_full = 0
    small_fn_tiled = 0
    occ_heavy_fn_full = 0
    occ_heavy_fn_tiled = 0
    dup_risk_tiled = 0

    for rec in gt_records_split:
        img_id = rec["image_id"]
        gt_boxes = rec["valid_boxes"]
        small_gts = [g for g in gt_boxes if g["is_small"]]
        heavy_gts = [g for g in gt_boxes if g["occlusion"] == 2]

        f_op = [p for p in full_preds.get(img_id, []) if p["score"] >= conf_op]
        t_op = [p for p in tiled_preds.get(img_id, []) if p["score"] >= conf_op]

        def _count_hits(preds: list[dict[str, Any]], subset: list[dict[str, Any]]) -> int:
            if not subset or not preds:
                return 0
            hits = 0
            by_c_gt: dict[int, list[dict[str, Any]]] = defaultdict(list)
            by_c_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for g in subset:
                by_c_gt[g["category"]].append(g)
            for p in preds:
                by_c_p[p["category"]].append(p)
            for cid, gl in by_c_gt.items():
                pl = by_c_p.get(cid, [])
                if not pl:
                    continue
                g_arr = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in gl], dtype=np.float64)
                p_arr = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in pl], dtype=np.float64)
                ious = compute_iou_matrix(p_arr, g_arr)
                matched = set()
                for pi in range(len(pl)):
                    bi = int(np.argmax(ious[pi]))
                    if ious[pi, bi] >= 0.50 and bi not in matched:
                        matched.add(bi)
                hits += len(matched)
            return hits

        f_small_hit = _count_hits(f_op, small_gts)
        t_small_hit = _count_hits(t_op, small_gts)
        f_heavy_hit = _count_hits(f_op, heavy_gts)
        t_heavy_hit = _count_hits(t_op, heavy_gts)

        small_fn_full += len(small_gts) - f_small_hit
        small_fn_tiled += len(small_gts) - t_small_hit
        occ_heavy_fn_full += len(heavy_gts) - f_heavy_hit
        occ_heavy_fn_tiled += len(heavy_gts) - t_heavy_hit

        # Check class confusion on tiled preds that miss same-class GT but overlap another-class GT >= 0.5
        if gt_boxes and t_op:
            g_arr = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in gt_boxes], dtype=np.float64)
            p_arr = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in t_op], dtype=np.float64)
            ious = compute_iou_matrix(p_arr, g_arr)
            for pi, p in enumerate(t_op):
                bi = int(np.argmax(ious[pi]))
                if ious[pi, bi] >= 0.50 and p["category"] != gt_boxes[bi]["category"]:
                    g_name = class_names[gt_boxes[bi]["category"]]
                    p_name = class_names[p["category"]]
                    confusion_pairs[f"{g_name} -> {p_name}"] += 1

        # Count high-overlap same-class pairs in tiled preds (residual duplicate indicator, IoU >= 0.40)
        if len(t_op) > 1:
            t_arr = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in t_op], dtype=np.float64)
            self_ious = compute_iou_matrix(t_arr, t_arr)
            for i in range(len(t_op)):
                for j in range(i + 1, len(t_op)):
                    if t_op[i]["category"] == t_op[j]["category"] and self_ious[i, j] >= 0.40:
                        dup_risk_tiled += 1

        per_img_stats.append({
            "image_id": img_id,
            "rec": rec,
            "small_gt_count": len(small_gts),
            "heavy_gt_count": len(heavy_gts),
            "full_small_hit": f_small_hit,
            "tiled_small_hit": t_small_hit,
            "gain": t_small_hit - f_small_hit,
            "tiled_miss_small": len(small_gts) - t_small_hit,
            "f_op": f_op,
            "t_op": t_op,
        })

    # Pick 3 representative examples from DISTINCT sequences:
    # 1) Best tiling gain on dense small objects
    best_gain = max(per_img_stats, key=lambda x: (x["gain"], x["small_gt_count"]))
    used_seqs = {best_gain["rec"].get("sequence_id") or best_gain["rec"]["stem"].split("_")[0]}

    # 2) Failure case from a different sequence: highest missed small objects + heavy occlusion
    cand_fail = [s for s in per_img_stats if (s["rec"].get("sequence_id") or s["rec"]["stem"].split("_")[0]) not in used_seqs]
    hard_fail = max(cand_fail, key=lambda x: (x["tiled_miss_small"], x["heavy_gt_count"]))
    used_seqs.add(hard_fail["rec"].get("sequence_id") or hard_fail["rec"]["stem"].split("_")[0])

    # 3) Diverse urban traffic scene from a third distinct sequence
    cand_urban = [s for s in per_img_stats if (s["rec"].get("sequence_id") or s["rec"]["stem"].split("_")[0]) not in used_seqs]
    dense_urban = max(cand_urban, key=lambda x: (len(x["rec"]["valid_boxes"]), x["gain"]))

    selected = [
        (best_gain, "Berhasil: Peningkatan Tiling Tertinggi pada Objek Kecil"),
        (hard_fail, "Gagal/Tantangan: False Negative Objek Kecil & Oklusi Padat"),
        (dense_urban, "Adegan Padat: Perbandingan Lalu Lintas Persimpangan"),
    ]

    examples_summary: list[dict[str, Any]] = []
    crops_dir = ensure_dir(out_dir / "crops")
    for item, tag in selected:
        rec = item["rec"]
        w, h = rec["width"], rec["height"]
        # Choose a 360x260 zoom ROI centered around densest cluster of small boxes
        small_boxes = [g for g in rec["valid_boxes"] if g["is_small"]]
        roi_w, roi_h = min(380, w), min(280, h)
        if small_boxes:
            cx = int(np.median([(b["x1"] + b["x2"]) / 2.0 for b in small_boxes]))
            cy = int(np.median([(b["y1"] + b["y2"]) / 2.0 for b in small_boxes]))
        else:
            cx, cy = w // 2, h // 2
        zx1 = max(0, min(w - roi_w, cx - roi_w // 2))
        zy1 = max(0, min(h - roi_h, cy - roi_h // 2))
        zx2, zy2 = zx1 + roi_w, zy1 + roi_h

        # Save comparison crop image
        img_bgr = load_image_bgr(resolve_path(rec["image_path"], root_dir))
        crop = img_bgr[zy1:zy2, zx1:zx2].copy()
        cv2.imwrite(str(crops_dir / f"{rec['image_id']}_crop.png"), crop)

        examples_summary.append({
            "image_id": rec["image_id"],
            "image_path": rec["image_path"],
            "tag": tag,
            "width": w,
            "height": h,
            "small_gt_count": item["small_gt_count"],
            "full_small_hit": item["full_small_hit"],
            "tiled_small_hit": item["tiled_small_hit"],
            "zoom_box": [zx1, zy1, zx2, zy2],
            "crop_path": (crops_dir / f"{rec['image_id']}_crop.png").relative_to(root_dir).as_posix(),
            "gt_boxes": rec["valid_boxes"],
            "ignored_regions": rec["ignored_regions"],
            "full_preds": item["f_op"],
            "tiled_preds": item["t_op"],
        })

    error_report = {
        "small_object_fn_full_image": small_fn_full,
        "small_object_fn_tiled": small_fn_tiled,
        "heavy_occlusion_fn_full_image": occ_heavy_fn_full,
        "heavy_occlusion_fn_tiled": occ_heavy_fn_tiled,
        "tiled_same_class_high_overlap_pairs_iou40": dup_risk_tiled,
        "top_class_confusions_tiled": confusion_pairs.most_common(15),
    }
    write_json(out_dir / "error_analysis.json", error_report)
    write_json(out_dir / "examples_summary.json", examples_summary)
    return error_report, examples_summary


def run_evaluate(
    config: dict[str, Any],
    root_dir: Path,
    phase: str,
    runs: list[str] | None = None,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate baseline full-image vs tiling candidates on validation, or frozen protocol on holdout."""
    set_seed(int(config["project"]["seed"]))
    prepared_dir = resolve_path(config["artifacts"]["prepared_dir"], root_dir)
    eval_dir = ensure_dir(resolve_path(config["artifacts"]["evaluation_dir"], root_dir))
    runs_dir = resolve_path(config["artifacts"]["runs_dir"], root_dir)
    data_dir = resolve_path(config["artifacts"]["data_dir"], root_dir)
    splits_meta = read_json(data_dir / "splits_meta.json")
    splits_csv_sha = sha256_file(resolve_path(splits_meta["splits_csv_path"], root_dir))

    official_names, _, yolo_to_official = get_visdrone_class_maps(config)
    gt_records = read_json(prepared_dir / "gt_records.json")
    eval_cfg = config["evaluator"]
    device = _select_device()

    if phase == "validation":
        if not runs:
            raise ValueError("--runs is required for validation phase.")
        run_id = runs[0]
        run_summary = read_json(runs_dir / run_id / "run_summary.json")
        ckpt_path = resolve_path(run_summary["best_checkpoint_path"], root_dir)
        ckpt_sha = sha256_file(ckpt_path)
        model = YOLO(str(ckpt_path))

        val_gt = gt_records["val"]
        val_out_base = ensure_dir(eval_dir / "validation" / "val")

        full_cfg = config["inference"]["full_image"]
        conf_eval = float(eval_cfg["ap_eval_conf_threshold"])
        conf_op = float(full_cfg["conf_op"])

        # 1. Full image validation
        full_preds = _run_inference_over_split(
            model, val_gt, root_dir, full_cfg, is_tiled=False,
            yolo_to_official=yolo_to_official, conf_eval=conf_eval, device=device,
        )
        full_metrics = evaluate_visdrone(
            gt_records=val_gt,
            predictions_by_image=full_preds,
            class_names=official_names,
            iou_thresholds=eval_cfg["iou_thresholds"],
            ignore_iof_thr=float(eval_cfg["ignore_region_iof_threshold"]),
            max_det_per_image=int(eval_cfg["max_detections_per_image"]),
            operating_conf=conf_op,
            operating_iou=float(eval_cfg["operating_point_iou"]),
        )
        _save_eval_tables(val_out_base / "full_image", full_metrics, full_preds, run_id, run_summary["best_checkpoint_path"])

        # 2. Tiling candidates validation
        cand_modes: list[tuple[str, dict[str, Any], bool]] = [("full_image", full_cfg, False)]
        cand_metrics: dict[str, dict[str, Any]] = {}
        cand_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for t_cfg in config["inference"]["tiling_candidates"]:
            t_name = t_cfg["name"]
            t_preds = _run_inference_over_split(
                model, val_gt, root_dir, t_cfg, is_tiled=True,
                yolo_to_official=yolo_to_official, conf_eval=conf_eval, device=device,
            )
            t_met = evaluate_visdrone(
                gt_records=val_gt,
                predictions_by_image=t_preds,
                class_names=official_names,
                iou_thresholds=eval_cfg["iou_thresholds"],
                ignore_iof_thr=float(eval_cfg["ignore_region_iof_threshold"]),
                max_det_per_image=int(eval_cfg["max_detections_per_image"]),
                operating_conf=float(t_cfg["conf_op"]),
                operating_iou=float(eval_cfg["operating_point_iou"]),
            )
            _save_eval_tables(val_out_base / t_name, t_met, t_preds, run_id, run_summary["best_checkpoint_path"])
            cand_modes.append((t_name, t_cfg, True))
            cand_metrics[t_name] = t_met
            cand_preds[t_name] = t_preds

        # 3. Benchmark latency across full_image + all tiling candidates on val
        bench_cfg = config["inference"]["latency_benchmark"]
        latency_res = _benchmark_latency(
            model=model,
            gt_records_split=val_gt,
            root_dir=root_dir,
            modes=cand_modes,
            yolo_to_official=yolo_to_official,
            device=device,
            warmup_n=int(bench_cfg["warmup_images"]),
            bench_n=int(bench_cfg["benchmark_images"]),
            half=bool(bench_cfg["half"]),
        )
        write_json(val_out_base / "latency_benchmark.json", latency_res)

        # 4. Select recommended tiling candidate using locked criteria
        # Primary: small_object_recall desc, tie-break 1: ap_50_95 desc, tie-break 2: latency_median_ms asc
        cand_rows: list[dict[str, Any]] = []
        best_name = None
        best_key = None

        all_rows_for_csv = [{
            "candidate": "full_image",
            "mode": "full_image",
            "ap_50_95": full_metrics["ap_50_95"],
            "ap_50": full_metrics["ap_50"],
            "overall_recall": full_metrics["slices"]["overall"]["recall"],
            "small_object_recall": full_metrics["slices"]["small"]["recall"],
            "latency_median_ms": latency_res["modes"]["full_image"]["median_ms"],
        }]

        for t_cfg in config["inference"]["tiling_candidates"]:
            t_name = t_cfg["name"]
            m = cand_metrics[t_name]
            lat_med = latency_res["modes"][t_name]["median_ms"]
            sm_rec = float(m["slices"]["small"]["recall"] or 0.0)
            ap_v = float(m["ap_50_95"] or 0.0)
            row = {
                "candidate": t_name,
                "mode": "tiled",
                "ap_50_95": m["ap_50_95"],
                "ap_50": m["ap_50"],
                "overall_recall": m["slices"]["overall"]["recall"],
                "small_object_recall": sm_rec,
                "latency_median_ms": lat_med,
            }
            all_rows_for_csv.append(row)
            cand_rows.append(row)
            key = (round(sm_rec, 6), round(ap_v, 6), -lat_med)
            if best_key is None or key > best_key:
                best_key = key
                best_name = t_name

        with open(val_out_base / "candidates_comparison.csv", "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=["candidate", "mode", "ap_50_95", "ap_50", "overall_recall", "small_object_recall", "latency_median_ms"])
            w.writeheader()
            for r in all_rows_for_csv:
                w.writerow(r)

        selected_tiling_cfg = next(c for c in config["inference"]["tiling_candidates"] if c["name"] == best_name)
        _analyze_errors_and_select_examples(
            gt_records_split=val_gt,
            full_preds=full_preds,
            tiled_preds=cand_preds[best_name],
            class_names=official_names,
            conf_op=conf_op,
            root_dir=root_dir,
            out_dir=val_out_base,
        )

        # 5. Freeze protocol.json
        protocol = {
            "protocol_version": "1.0",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(config["project"]["seed"]),
            "splits_csv_path": splits_meta["splits_csv_path"],
            "splits_csv_sha256": splits_csv_sha,
            "run_id": run_id,
            "checkpoint_path": run_summary["best_checkpoint_path"],
            "checkpoint_sha256": ckpt_sha,
            "validation_split": "val",
            "holdout_split": "test-dev",
            "evaluator": eval_cfg,
            "selection_criteria": config["inference"]["selection_criteria"],
            "full_image": full_cfg,
            "selected_tiling": selected_tiling_cfg,
            "recommended_mode": "tiled",
            "validation_candidates": all_rows_for_csv,
            "class_names_official": {str(k): v for k, v in official_names.items()},
        }
        write_json(eval_dir / "protocol.json", protocol)
        return protocol

    elif phase == "holdout":
        if protocol_path is None:
            raise ValueError("--protocol is required for holdout phase.")
        protocol = read_json(protocol_path)
        if splits_csv_sha != protocol["splits_csv_sha256"]:
            raise RuntimeError("splits.csv SHA-256 mismatch against protocol.json!")
        ckpt_path = resolve_path(protocol["checkpoint_path"], root_dir)
        if sha256_file(ckpt_path) != protocol["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint SHA-256 mismatch against protocol.json!")

        model = YOLO(str(ckpt_path))
        holdout_split = protocol["holdout_split"]
        holdout_gt = gt_records[holdout_split]
        holdout_base = ensure_dir(eval_dir / "holdout" / holdout_split)

        eval_cfg_p = protocol["evaluator"]
        conf_eval = float(eval_cfg_p["ap_eval_conf_threshold"])
        full_cfg = protocol["full_image"]
        tiled_cfg = protocol["selected_tiling"]
        tiled_name = tiled_cfg["name"]

        full_preds = _run_inference_over_split(
            model, holdout_gt, root_dir, full_cfg, is_tiled=False,
            yolo_to_official=yolo_to_official, conf_eval=conf_eval, device=device,
        )
        full_metrics = evaluate_visdrone(
            gt_records=holdout_gt,
            predictions_by_image=full_preds,
            class_names=official_names,
            iou_thresholds=eval_cfg_p["iou_thresholds"],
            ignore_iof_thr=float(eval_cfg_p["ignore_region_iof_threshold"]),
            max_det_per_image=int(eval_cfg_p["max_detections_per_image"]),
            operating_conf=float(full_cfg["conf_op"]),
            operating_iou=float(eval_cfg_p["operating_point_iou"]),
        )
        _save_eval_tables(holdout_base / "full_image", full_metrics, full_preds, protocol["run_id"], protocol["checkpoint_path"])

        tiled_preds = _run_inference_over_split(
            model, holdout_gt, root_dir, tiled_cfg, is_tiled=True,
            yolo_to_official=yolo_to_official, conf_eval=conf_eval, device=device,
        )
        tiled_metrics = evaluate_visdrone(
            gt_records=holdout_gt,
            predictions_by_image=tiled_preds,
            class_names=official_names,
            iou_thresholds=eval_cfg_p["iou_thresholds"],
            ignore_iof_thr=float(eval_cfg_p["ignore_region_iof_threshold"]),
            max_det_per_image=int(eval_cfg_p["max_detections_per_image"]),
            operating_conf=float(tiled_cfg["conf_op"]),
            operating_iou=float(eval_cfg_p["operating_point_iou"]),
        )
        _save_eval_tables(holdout_base / tiled_name, tiled_metrics, tiled_preds, protocol["run_id"], protocol["checkpoint_path"])

        bench_cfg = config["inference"]["latency_benchmark"]
        latency_res = _benchmark_latency(
            model=model,
            gt_records_split=holdout_gt,
            root_dir=root_dir,
            modes=[("full_image", full_cfg, False), (tiled_name, tiled_cfg, True)],
            yolo_to_official=yolo_to_official,
            device=device,
            warmup_n=int(bench_cfg["warmup_images"]),
            bench_n=int(bench_cfg["benchmark_images"]),
            half=bool(bench_cfg["half"]),
        )
        write_json(holdout_base / "latency_benchmark.json", latency_res)

        error_report, examples_summary = _analyze_errors_and_select_examples(
            gt_records_split=holdout_gt,
            full_preds=full_preds,
            tiled_preds=tiled_preds,
            class_names=official_names,
            conf_op=float(tiled_cfg["conf_op"]),
            root_dir=root_dir,
            out_dir=holdout_base,
        )

        return {
            "phase": "holdout",
            "split": holdout_split,
            "full_image": full_metrics,
            tiled_name: tiled_metrics,
            "latency_summary": {k: {m_k: m_v for m_k, m_v in v.items() if m_k != "per_image_total_ms"} for k, v in latency_res["modes"].items()},
            "error_analysis": error_report,
            "examples_count": len(examples_summary),
        }
    else:
        raise ValueError(f"Unsupported evaluation phase: {phase}")


def run_predict(
    config: dict[str, Any],
    root_dir: Path,
    protocol_path: Path,
    input_path: Path,
    output_dir: Path,
    mode: str = "recommended",
) -> dict[str, Any]:
    """Run CLI inference on single image or folder with error isolation, overlay, evaluator txt, and JSON export."""
    protocol = read_json(protocol_path)
    ckpt_path = resolve_path(protocol["checkpoint_path"], root_dir)
    if sha256_file(ckpt_path) != protocol["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA-256 mismatch against protocol.json!")

    official_names, _, yolo_to_official = get_visdrone_class_maps(config)
    device = _select_device()
    model = YOLO(str(ckpt_path))

    use_mode = protocol["recommended_mode"] if mode == "recommended" else mode
    is_tiled = use_mode == "tiled"
    mode_cfg = protocol["selected_tiling"] if is_tiled else protocol["full_image"]

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    ensure_dir(output_dir)
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = sorted([p for p in input_path.rglob("*") if p.is_file()])
    else:
        raise ValueError(f"Unsupported input path type: {input_path}")

    file_statuses: list[dict[str, Any]] = []
    used_names: Counter[str] = Counter()

    for fp in files:
        # Ensure unique output stem even for nested files with identical names
        base_stem = fp.stem
        used_names[base_stem] += 1
        out_stem = base_stem if used_names[base_stem] == 1 else f"{base_stem}_{used_names[base_stem]}"

        if fp.suffix.lower() not in IMAGE_EXTS:
            file_statuses.append({
                "input": str(fp),
                "status": "error_unsupported_format",
                "error": f"Unsupported file extension: {fp.suffix}",
                "json_output": None,
            })
            continue

        try:
            img_bgr = load_image_bgr(fp)
        except Exception as exc:
            file_statuses.append({
                "input": str(fp),
                "status": "error_corrupt_image",
                "error": str(exc),
                "json_output": None,
            })
            continue

        if is_tiled:
            preds, timing = predict_tiled(
                model=model,
                img_bgr=img_bgr,
                yolo_to_official=yolo_to_official,
                tile_size=int(mode_cfg["tile_size"]),
                overlap=float(mode_cfg["overlap"]),
                imgsz=int(mode_cfg["imgsz"]),
                conf=float(mode_cfg["conf_op"]),
                tile_nms_iou=float(mode_cfg["tile_nms_iou"]),
                merge_nms_iou=float(mode_cfg["merge_nms_iou"]),
                max_det=int(mode_cfg["max_det"]),
                device=device,
                half=False,
            )
        else:
            preds, timing = predict_full_image(
                model=model,
                img_bgr=img_bgr,
                yolo_to_official=yolo_to_official,
                imgsz=int(mode_cfg["imgsz"]),
                conf=float(mode_cfg["conf_op"]),
                nms_iou=float(mode_cfg["nms_iou"]),
                max_det=int(mode_cfg["max_det"]),
                device=device,
                half=False,
            )

        h, w = img_bgr.shape[:2]
        json_boxes = []
        eval_lines = []
        overlay = img_bgr.copy()

        for p in preds:
            cid = int(p["category"])
            cname = official_names[cid]
            x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
            bw, bh = x2 - x1, y2 - y1
            sc = float(p["score"])
            json_boxes.append({
                "category_id": cid,
                "category_name": cname,
                "confidence": round(sc, 6),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "bbox_ltwh": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
            })
            eval_lines.append(f"{x1:.2f},{y1:.2f},{bw:.2f},{bh:.2f},{sc:.6f},{cid},-1,-1")
            cv2.rectangle(overlay, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (14, 165, 233), 2)
            cv2.putText(
                overlay,
                f"{cname} {sc:.2f}",
                (int(round(x1)), max(12, int(round(y1)) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (14, 165, 233),
                1,
                cv2.LINE_AA,
            )

        json_out = output_dir / f"{out_stem}_predictions.json"
        txt_out = output_dir / f"{out_stem}_eval.txt"
        overlay_out = output_dir / f"{out_stem}_overlay.png"

        payload = {
            "input_path": str(fp),
            "image_width": w,
            "image_height": h,
            "inference_mode": mode_cfg.get("name", use_mode),
            "is_tiled": is_tiled,
            "count": len(json_boxes),
            "timing_ms": {k: round(float(v), 3) for k, v in timing.items()},
            "boxes": json_boxes,
        }
        write_json(json_out, payload)
        txt_out.write_text("\n".join(eval_lines) + ("\n" if eval_lines else ""), encoding="utf-8")
        cv2.imwrite(str(overlay_out), overlay)

        # Consistency check: JSON count == evaluator lines count
        assert len(json_boxes) == len(eval_lines), "JSON and evaluator output mismatch"

        file_statuses.append({
            "input": str(fp),
            "status": "ok",
            "error": "",
            "count": len(json_boxes),
            "json_output": json_out.as_posix(),
            "eval_txt_output": txt_out.as_posix(),
            "overlay_output": overlay_out.as_posix(),
        })

    summary = {
        "inference_mode": mode_cfg.get("name", use_mode),
        "total_inputs": len(files),
        "succeeded": sum(1 for s in file_statuses if s["status"] == "ok"),
        "failed": sum(1 for s in file_statuses if s["status"] != "ok"),
        "files": file_statuses,
    }
    write_json(output_dir / "batch_summary.json", summary)
    return summary
