from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from .data_audit import scan_dataset_splits, write_issues_csv
from .utils import (
    ensure_dir,
    get_visdrone_class_maps,
    link_or_copy,
    resolve_path,
    sha256_file,
    write_json,
)


def run_prepare(config: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    """Prepare YOLO labels, image links, gt_records.json, and deterministic splits.csv."""
    data_dir = ensure_dir(resolve_path(config["artifacts"]["data_dir"], root_dir))
    prepared_dir = ensure_dir(resolve_path(config["artifacts"]["prepared_dir"], root_dir))
    official_names, official_to_yolo, _ = get_visdrone_class_maps(config)
    small_area_thr = int(config["data"]["small_object_max_area"])
    ignore_cat = int(config["data"]["ignore_region_category"])

    audit_summary, samples, issues = scan_dataset_splits(config, root_dir)

    # Sort deterministically by split order then image_id
    split_order = {"train": 0, "val": 1, "test-dev": 2}
    samples_sorted = sorted(samples, key=lambda r: (split_order.get(r["split"], 99), r["image_id"]))

    gt_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test-dev": []}
    splits_rows: list[dict[str, Any]] = []
    link_modes: Counter[str] = Counter()
    reconciliation: dict[str, dict[str, int]] = {}

    for sp in ["train", "val", "test-dev"]:
        reconciliation[sp] = {
            "total_scanned": 0,
            "included_valid": 0,
            "excluded": 0,
            "negative_images": 0,
            "valid_boxes": 0,
            "small_boxes": 0,
            "ignored_regions": 0,
        }

    for rec in samples_sorted:
        sp = rec["split"]
        reconciliation[sp]["total_scanned"] += 1
        group_id = f"seq_{rec['sequence_id']}"

        if rec["exclude_from_split"]:
            reconciliation[sp]["excluded"] += 1
            splits_rows.append({
                "image_id": rec["image_id"],
                "split": sp,
                "group_id": group_id,
                "sequence_id": rec["sequence_id"],
                "width": rec["width"],
                "height": rec["height"],
                "valid_label_count": rec["valid_box_count"],
                "ignored_region_count": rec["ignored_region_count"],
                "other_count": rec["other_box_count"],
                "small_object_count": sum(1 for b in rec["valid_targets"] if b["area"] < small_area_thr),
                "image_path": rec["image_path"],
                "annotation_path": rec["annotation_path"],
                "yolo_label_path": "",
                "excluded": True,
                "exclude_reason": rec["exclude_reason"],
            })
            continue

        src_img = resolve_path(rec["image_path"], root_dir)
        dst_img = prepared_dir / "images" / sp / src_img.name
        mode = link_or_copy(src_img, dst_img)
        link_modes[mode] += 1

        dst_lbl = prepared_dir / "labels" / sp / f"{rec['stem']}.txt"
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        w, h = float(rec["width"]), float(rec["height"])
        yolo_lines: list[str] = []
        valid_gt_list: list[dict[str, Any]] = []
        small_cnt = 0

        for b in rec["valid_targets"]:
            yolo_cls = official_to_yolo[b["category"]]
            xc = ((b["x1"] + b["x2"]) / 2.0) / w
            yc = ((b["y1"] + b["y2"]) / 2.0) / h
            bw = b["width"] / w
            bh = b["height"] / h
            xc = min(max(xc, 0.0), 1.0)
            yc = min(max(yc, 0.0), 1.0)
            bw = min(max(bw, 0.0), 1.0)
            bh = min(max(bh, 0.0), 1.0)
            yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            is_small = bool(b["area"] < small_area_thr)
            if is_small:
                small_cnt += 1
            valid_gt_list.append({
                "x1": b["x1"],
                "y1": b["y1"],
                "x2": b["x2"],
                "y2": b["y2"],
                "width": b["width"],
                "height": b["height"],
                "area": b["area"],
                "category": b["category"],
                "yolo_class": yolo_cls,
                "is_small": is_small,
                "occlusion": b["occlusion"],
                "truncation": b["truncation"],
            })

        with open(dst_lbl, "w", encoding="utf-8", newline="\n") as lf:
            if yolo_lines:
                lf.write("\n".join(yolo_lines) + "\n")

        ignored_regions = [
            {"x1": m["x1"], "y1": m["y1"], "x2": m["x2"], "y2": m["y2"]}
            for m in rec["eval_meta_boxes"]
            if m["category"] == ignore_cat or (m["category"] in official_names and m["score"] == 0)
        ]

        reconciliation[sp]["included_valid"] += 1
        if len(valid_gt_list) == 0:
            reconciliation[sp]["negative_images"] += 1
        reconciliation[sp]["valid_boxes"] += len(valid_gt_list)
        reconciliation[sp]["small_boxes"] += small_cnt
        reconciliation[sp]["ignored_regions"] += len(ignored_regions)

        rel_lbl = dst_lbl.relative_to(root_dir).as_posix()
        gt_records[sp].append({
            "image_id": rec["image_id"],
            "stem": rec["stem"],
            "split": sp,
            "image_path": rec["image_path"],
            "prepared_image_path": dst_img.relative_to(root_dir).as_posix(),
            "yolo_label_path": rel_lbl,
            "width": rec["width"],
            "height": rec["height"],
            "valid_boxes": valid_gt_list,
            "ignored_regions": ignored_regions,
        })

        splits_rows.append({
            "image_id": rec["image_id"],
            "split": sp,
            "group_id": group_id,
            "sequence_id": rec["sequence_id"],
            "width": rec["width"],
            "height": rec["height"],
            "valid_label_count": len(valid_gt_list),
            "ignored_region_count": len(ignored_regions),
            "other_count": rec["other_box_count"],
            "small_object_count": small_cnt,
            "image_path": rec["image_path"],
            "annotation_path": rec["annotation_path"],
            "yolo_label_path": rel_lbl,
            "excluded": False,
            "exclude_reason": "",
        })

    splits_csv_path = data_dir / "splits.csv"
    fieldnames = [
        "image_id",
        "split",
        "group_id",
        "sequence_id",
        "width",
        "height",
        "valid_label_count",
        "ignored_region_count",
        "other_count",
        "small_object_count",
        "image_path",
        "annotation_path",
        "yolo_label_path",
        "excluded",
        "exclude_reason",
    ]
    with open(splits_csv_path, "w", encoding="utf-8", newline="\n") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for row in splits_rows:
            writer.writerow(row)

    splits_sha = sha256_file(splits_csv_path)

    # Write Ultralytics dataset.yaml with relative paths
    dataset_yaml = {
        "path": config["artifacts"]["prepared_dir"],
        "train": "images/train",
        "val": "images/val",
        "test": "images/test-dev",
        "names": {official_to_yolo[k]: official_names[k] for k in sorted(official_names.keys())},
    }
    with open(prepared_dir / "dataset.yaml", "w", encoding="utf-8", newline="\n") as yf:
        yaml.safe_dump(dataset_yaml, yf, sort_keys=False, allow_unicode=True)

    write_json(prepared_dir / "gt_records.json", gt_records, indent=2)
    write_json(data_dir / "audit.json", audit_summary, indent=2)
    write_issues_csv(issues, data_dir / "issues.csv")

    meta = {
        "seed": config["project"]["seed"],
        "splits_csv_path": splits_csv_path.relative_to(root_dir).as_posix(),
        "splits_csv_sha256": splits_sha,
        "grouping_criteria": "Official VisDrone split preserved; sequence ID prefix (seq_<sequence_id>) recorded as group_id; cross-split exact SHA-256 duplicates touching holdout excluded from non-holdout.",
        "ignore_region_training_policy": config["data"]["ignore_region_training_policy"],
        "small_object_max_area_px2": small_area_thr,
        "class_mapping_official_to_yolo": {str(k): v for k, v in official_to_yolo.items()},
        "class_names_official": {str(k): v for k, v in official_names.items()},
        "image_link_modes": dict(link_modes),
        "reconciliation": reconciliation,
    }
    write_json(data_dir / "splits_meta.json", meta, indent=2)
    return meta
