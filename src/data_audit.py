from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .utils import (
    ensure_dir,
    get_system_inventory,
    get_visdrone_class_maps,
    read_json,
    resolve_path,
    sha256_file,
    write_json,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_sequence_id(stem: str) -> str:
    """Extract sequence identifier from VisDrone filename stem (e.g. '0000001' from '0000001_02999_d_0000005')."""
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0].isdigit():
        return parts[0]
    return stem


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for perceptual duplicate detection."""
    image.draft("L", (64, 64))
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def parse_visdrone_annotation_file(
    ann_path: Path,
    img_w: int,
    img_h: int,
    sample_id: str,
    split_name: str,
    valid_target_ids: set[int],
    ignore_cat: int = 0,
    other_cat: int = 11,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Parse one VisDrone annotation file with consistent validation and repair rules.

    Returns:
        valid_targets: parsed boxes with category in 1..10 and positive area after optional clipping
        eval_meta_boxes: all preserved metadata boxes (ignored regions cat=0, others cat=11, score=0)
        issues: list of issue/repair records for issues.csv
    """
    valid_targets: list[dict[str, Any]] = []
    eval_meta_boxes: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    if not ann_path.exists():
        issues.append({
            "sample_id": sample_id,
            "split": split_name,
            "source": str(ann_path.as_posix()),
            "issue_type": "missing_annotation",
            "decision": "excluded",
            "reason": "Annotation file not found for image stem.",
        })
        return valid_targets, eval_meta_boxes, issues

    with open(ann_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    trailing_comma_lines = 0
    clipped_lines = 0

    for line_idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split(",")
        if len(parts) == 9 and parts[-1].strip() == "":
            parts = parts[:-1]
            trailing_comma_lines += 1

        if len(parts) != 8:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "malformed_row",
                "decision": "excluded_row",
                "reason": f"Expected 8 columns, got {len(parts)}: {stripped[:80]}",
            })
            continue

        try:
            left, top, width, height, score, category, truncation, occlusion = [int(float(x.strip())) for x in parts]
        except ValueError:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "non_numeric_field",
                "decision": "excluded_row",
                "reason": f"Non-numeric field in row: {stripped[:80]}",
            })
            continue

        valid_cats = valid_target_ids | {ignore_cat, other_cat}
        if category not in valid_cats:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "invalid_category",
                "decision": "excluded_row",
                "reason": f"Unexpected category={category}.",
            })
            continue

        if score not in {0, 1} or truncation not in {0, 1} or occlusion not in {0, 1, 2}:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "attribute_out_of_range",
                "decision": "kept_with_warning",
                "reason": f"Out-of-range attributes score={score}, truncation={truncation}, occlusion={occlusion}.",
            })

        if width <= 0 or height <= 0:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "non_positive_box",
                "decision": "excluded_row",
                "reason": f"Non-positive dimensions w={width}, h={height}.",
            })
            continue

        x1_orig, y1_orig = left, top
        x2_orig, y2_orig = left + width, top + height
        x1 = max(0, min(img_w, x1_orig))
        y1 = max(0, min(img_h, y1_orig))
        x2 = max(0, min(img_w, x2_orig))
        y2 = max(0, min(img_h, y2_orig))

        was_clipped = (x1 != x1_orig) or (y1 != y1_orig) or (x2 != x2_orig) or (y2 != y2_orig)
        if was_clipped:
            clipped_lines += 1

        w_clip = x2 - x1
        h_clip = y2 - y1
        if w_clip <= 0 or h_clip <= 0:
            issues.append({
                "sample_id": sample_id,
                "split": split_name,
                "source": f"{ann_path.as_posix()}:L{line_idx}",
                "issue_type": "out_of_bounds_empty",
                "decision": "excluded_row",
                "reason": f"Box completely outside image ({img_w}x{img_h}): [{x1_orig},{y1_orig},{x2_orig},{y2_orig}].",
            })
            continue

        area = int(w_clip * h_clip)
        rec = {
            "left": int(x1),
            "top": int(y1),
            "width": int(w_clip),
            "height": int(h_clip),
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "area": area,
            "score": int(score),
            "category": int(category),
            "truncation": int(truncation),
            "occlusion": int(occlusion),
            "clipped": bool(was_clipped),
        }

        if category in valid_target_ids:
            # Note: VisDrone annotations have score=0 on some hard/ignored objects even when category in 1..10;
            # Keep them in eval_meta_boxes if score==0 so evaluator matches VisDrone rules, and also record in valid_targets if score==1 (or record score).
            if score == 0:
                eval_meta_boxes.append(rec)
            else:
                valid_targets.append(rec)
        else:
            eval_meta_boxes.append(rec)

    if trailing_comma_lines > 0:
        issues.append({
            "sample_id": sample_id,
            "split": split_name,
            "source": ann_path.as_posix(),
            "issue_type": "trailing_comma_repaired",
            "decision": "repaired",
            "reason": f"Stripped trailing comma on {trailing_comma_lines} annotation line(s).",
        })
    if clipped_lines > 0:
        issues.append({
            "sample_id": sample_id,
            "split": split_name,
            "source": ann_path.as_posix(),
            "issue_type": "bbox_clipped_to_bounds",
            "decision": "repaired",
            "reason": f"Clipped {clipped_lines} out-of-bounds box(es) to image bounds {img_w}x{img_h}.",
        })

    return valid_targets, eval_meta_boxes, issues


def scan_dataset_splits(config: dict[str, Any], root_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Scan all configured splits (train, val, test-dev) with unified validation rules.
    Returns (summary_by_split, sample_records, issues).
    """
    official_names, _, _ = get_visdrone_class_maps(config)
    valid_target_ids = set(official_names.keys())
    ignore_cat = int(config["data"]["ignore_region_category"])
    other_cat = int(config["data"]["other_category"])
    small_area_thr = int(config["data"]["small_object_max_area"])
    dhash_thr = int(config["data"]["leakage"]["dhash_threshold"])

    all_samples: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []
    split_summaries: dict[str, Any] = {}

    for split_key, split_cfg in config["data"]["splits"].items():
        split_name = split_cfg["name"]
        img_dir = resolve_path(split_cfg["images"], root_dir)
        ann_dir = resolve_path(split_cfg["annotations"], root_dir)
        manifest_path = resolve_path(split_cfg["manifest"], root_dir)

        manifest_data = read_json(manifest_path) if manifest_path.exists() else {}
        manifest_mismatches = 0
        manifest_checked = 0

        img_files = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        ann_files = sorted([p for p in ann_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])

        img_stems = {p.stem: p for p in img_files}
        ann_stems = {p.stem: p for p in ann_files}

        # Check orphan annotations without matching images
        for stem, ann_p in sorted(ann_stems.items()):
            if stem not in img_stems:
                all_issues.append({
                    "sample_id": f"{split_name}__{stem}",
                    "split": split_name,
                    "source": ann_p.relative_to(root_dir).as_posix(),
                    "issue_type": "orphan_annotation",
                    "decision": "excluded",
                    "reason": "Annotation file has no matching image stem.",
                })

        class_counts: Counter[int] = Counter()
        meta_cat_counts: Counter[int] = Counter()
        occlusion_counts: Counter[int] = Counter()
        truncation_counts: Counter[int] = Counter()
        areas: list[int] = []
        boxes_per_image: list[int] = []
        resolutions: Counter[str] = Counter()
        small_count = 0
        negative_images = 0
        score_zero_target_count = 0
        valid_images = 0
        corrupt_images = 0

        def _process_one(item: tuple[str, Path]) -> dict[str, Any]:
            stem, img_p = item
            sample_id = f"{split_name}__{stem}"
            rel_img = img_p.relative_to(root_dir).as_posix()
            ann_p = ann_stems.get(stem, ann_dir / f"{stem}.txt")
            rel_ann = ann_p.relative_to(root_dir).as_posix()
            local_issues: list[dict[str, Any]] = []
            local_checked = 0
            local_mismatches = 0

            if manifest_data:
                for sub_p in (img_p, ann_p):
                    if sub_p.exists():
                        rel_from_raw = sub_p.relative_to(img_dir.parent.parent).as_posix()
                        if rel_from_raw in manifest_data:
                            local_checked += 1
                            if sha256_file(sub_p) != manifest_data[rel_from_raw]:
                                local_mismatches += 1
                                local_issues.append({
                                    "sample_id": sample_id,
                                    "split": split_name,
                                    "source": sub_p.relative_to(root_dir).as_posix(),
                                    "issue_type": "manifest_sha256_mismatch",
                                    "decision": "flagged",
                                    "reason": "File SHA-256 differs from dataset manifest.",
                                })

            try:
                with Image.open(img_p) as im:
                    w, h = im.size
                    orient = im.getexif().get(274, 1)
                    if orient in (5, 6, 7, 8):
                        w, h = h, w
                    dhash_val = compute_dhash(im)
            except Exception as exc:
                local_issues.append({
                    "sample_id": sample_id,
                    "split": split_name,
                    "source": rel_img,
                    "issue_type": "corrupt_image",
                    "decision": "excluded",
                    "reason": f"Failed to decode image: {exc}",
                })
                return {"ok": False, "issues": local_issues, "checked": local_checked, "mismatches": local_mismatches}

            img_sha256 = sha256_file(img_p)
            valid_targets, eval_meta_boxes, file_issues = parse_visdrone_annotation_file(
                ann_path=ann_p,
                img_w=w,
                img_h=h,
                sample_id=sample_id,
                split_name=split_name,
                valid_target_ids=valid_target_ids,
                ignore_cat=ignore_cat,
                other_cat=other_cat,
            )
            for iss in file_issues:
                src_s = iss["source"]
                try:
                    p_obj = Path(src_s)
                    if p_obj.is_absolute():
                        iss["source"] = p_obj.relative_to(root_dir).as_posix()
                    elif ":" in src_s and not src_s.startswith("dataset/"):
                        p_part, line_part = src_s.rsplit(":", 1)
                        iss["source"] = f"{Path(p_part).relative_to(root_dir).as_posix()}:{line_part}"
                except Exception:
                    pass
                local_issues.append(iss)

            return {
                "ok": ann_p.exists(),
                "issues": local_issues,
                "checked": local_checked,
                "mismatches": local_mismatches,
                "sample": {
                    "image_id": sample_id,
                    "stem": stem,
                    "split": split_name,
                    "sequence_id": extract_sequence_id(stem),
                    "image_path": rel_img,
                    "annotation_path": rel_ann,
                    "width": w,
                    "height": h,
                    "image_sha256": img_sha256,
                    "dhash": dhash_val,
                    "valid_box_count": len(valid_targets),
                    "ignored_region_count": sum(1 for m in eval_meta_boxes if m["category"] == ignore_cat),
                    "other_box_count": sum(1 for m in eval_meta_boxes if m["category"] == other_cat),
                    "score_zero_target_count": sum(1 for m in eval_meta_boxes if m["category"] in valid_target_ids and m["score"] == 0),
                    "valid_targets": valid_targets,
                    "eval_meta_boxes": eval_meta_boxes,
                    "exclude_from_split": False,
                    "exclude_reason": "",
                } if ann_p.exists() else None,
            }

        sorted_items = sorted(img_stems.items())
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_process_one, sorted_items))

        for res in results:
            manifest_checked += res["checked"]
            manifest_mismatches += res["mismatches"]
            all_issues.extend(res["issues"])
            if not res["ok"]:
                if any(i["issue_type"] == "corrupt_image" for i in res["issues"]):
                    corrupt_images += 1
                continue
            sample = res["sample"]
            w, h = sample["width"], sample["height"]
            valid_targets = sample["valid_targets"]
            eval_meta_boxes = sample["eval_meta_boxes"]

            valid_images += 1
            resolutions[f"{w}x{h}"] += 1
            boxes_per_image.append(len(valid_targets))
            if len(valid_targets) == 0:
                negative_images += 1

            for b in valid_targets:
                class_counts[b["category"]] += 1
                occlusion_counts[b["occlusion"]] += 1
                truncation_counts[b["truncation"]] += 1
                areas.append(b["area"])
                if b["area"] < small_area_thr:
                    small_count += 1

            for m in eval_meta_boxes:
                meta_cat_counts[m["category"]] += 1
                if m["category"] in valid_target_ids and m["score"] == 0:
                    score_zero_target_count += 1

            all_samples.append(sample)

        arr_areas = np.array(areas, dtype=np.float64) if areas else np.array([0.0])
        arr_density = np.array(boxes_per_image, dtype=np.float64) if boxes_per_image else np.array([0.0])

        split_summaries[split_name] = {
            "raw_image_files": len(img_files),
            "raw_annotation_files": len(ann_files),
            "valid_images": valid_images,
            "corrupt_images": corrupt_images,
            "negative_images": negative_images,
            "manifest_files_checked": manifest_checked,
            "manifest_mismatches": manifest_mismatches,
            "valid_target_boxes": int(sum(class_counts.values())),
            "ignored_region_boxes": int(meta_cat_counts.get(ignore_cat, 0)),
            "other_category_boxes": int(meta_cat_counts.get(other_cat, 0)),
            "score_zero_target_boxes": int(score_zero_target_count),
            "small_objects_count": int(small_count),
            "small_objects_pct": round(100.0 * small_count / max(1, sum(class_counts.values())), 2),
            "box_density": {
                "mean": round(float(np.mean(arr_density)), 2),
                "median": round(float(np.median(arr_density)), 2),
                "min": int(np.min(arr_density)),
                "max": int(np.max(arr_density)),
            },
            "box_area_px2": {
                "mean": round(float(np.mean(arr_areas)), 2),
                "median": round(float(np.median(arr_areas)), 2),
                "p10": round(float(np.percentile(arr_areas, 10)), 2),
                "p90": round(float(np.percentile(arr_areas, 90)), 2),
            },
            "class_counts": {official_names[k]: int(class_counts.get(k, 0)) for k in sorted(official_names.keys())},
            "occlusion_counts": {
                "0_no_occlusion": int(occlusion_counts.get(0, 0)),
                "1_partial_occlusion": int(occlusion_counts.get(1, 0)),
                "2_heavy_occlusion": int(occlusion_counts.get(2, 0)),
            },
            "truncation_counts": {
                "0_no_truncation": int(truncation_counts.get(0, 0)),
                "1_truncated": int(truncation_counts.get(1, 0)),
            },
            "top_resolutions": dict(resolutions.most_common(10)),
        }

    # Cross-split leakage audit: exact SHA-256, sequence overlap, perceptual dhash
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in all_samples:
        by_sha[s["image_sha256"]].append(s)
        by_seq[s["sequence_id"]].append(s)

    exact_dup_cross_split = []
    for sha_val, recs in by_sha.items():
        splits_present = sorted({r["split"] for r in recs})
        if len(splits_present) > 1:
            exact_dup_cross_split.append({
                "sha256": sha_val,
                "splits": splits_present,
                "sample_ids": [r["image_id"] for r in recs],
            })
            for r in recs:
                if r["split"] != config["data"]["leakage"]["protect_holdout_split"] and config["data"]["leakage"]["protect_holdout_split"] in splits_present:
                    r["exclude_from_split"] = True
                    r["exclude_reason"] = "Exact duplicate of holdout image."
                    decision = "excluded_from_non_holdout"
                else:
                    decision = "reviewed_kept"
                all_issues.append({
                    "sample_id": r["image_id"],
                    "split": r["split"],
                    "source": r["image_path"],
                    "issue_type": "cross_split_exact_duplicate",
                    "decision": decision,
                    "reason": f"Exact SHA-256 match across splits {splits_present}.",
                })

    seq_cross_split = []
    for seq_id, recs in sorted(by_seq.items()):
        splits_present = sorted({r["split"] for r in recs})
        if len(splits_present) > 1:
            seq_cross_split.append({
                "sequence_id": seq_id,
                "splits": splits_present,
                "counts_per_split": dict(Counter(r["split"] for r in recs)),
            })
            all_issues.append({
                "sample_id": f"seq__{seq_id}",
                "split": ",".join(splits_present),
                "source": f"sequence:{seq_id}",
                "issue_type": "cross_split_sequence_overlap",
                "decision": "reviewed_sequence_overlap",
                "reason": f"Sequence {seq_id} appears across splits {splits_present}.",
            })

    # Perceptual dhash comparison between holdout/val vs train (fast integer XOR popcount)
    holdout_name = config["data"]["leakage"]["protect_holdout_split"]
    near_dups = []
    split_groups = defaultdict(list)
    for s in all_samples:
        split_groups[s["split"]].append(s)

    compare_pairs = [("train", "val"), ("train", holdout_name), ("val", holdout_name)]
    for sp_a, sp_b in compare_pairs:
        recs_a = split_groups.get(sp_a, [])
        recs_b = split_groups.get(sp_b, [])
        hashes_a = np.array([r["dhash"] for r in recs_a], dtype=np.uint64)
        for rb in recs_b:
            hb = np.uint64(rb["dhash"])
            xor_vals = np.bitwise_xor(hashes_a, hb)
            # Fast bitcount via unpackbits (64 bits per uint64)
            dists = np.unpackbits(xor_vals.view(np.uint8)).reshape(-1, 64).sum(axis=1)
            matches = np.where(dists <= dhash_thr)[0]
            for idx in matches:
                ra = recs_a[int(idx)]
                dist = int(dists[int(idx)])
                if ra["image_sha256"] == rb["image_sha256"]:
                    continue
                near_dups.append({
                    "sample_a": ra["image_id"],
                    "sample_b": rb["image_id"],
                    "dhash_distance": dist,
                })
                all_issues.append({
                    "sample_id": ra["image_id"],
                    "split": ra["split"],
                    "source": ra["image_path"],
                    "issue_type": "near_duplicate_dhash",
                    "decision": "reviewed_kept_distinct_frame",
                    "reason": f"Perceptual dhash distance={dist} (<= {dhash_thr}) against {rb['image_id']}.",
                })

    audit_summary = {
        "project": config["project"]["name"],
        "seed": config["project"]["seed"],
        "system_inventory": get_system_inventory(root_dir),
        "small_object_threshold_px2": small_area_thr,
        "ignore_region_training_policy": config["data"]["ignore_region_training_policy"],
        "splits": split_summaries,
        "leakage_audit": {
            "cross_split_exact_duplicates": exact_dup_cross_split,
            "cross_split_sequence_overlaps": seq_cross_split,
            "near_duplicate_dhash_candidates": near_dups[:200],
            "near_duplicate_total_count": len(near_dups),
            "dhash_threshold": dhash_thr,
        },
        "issues_count_by_type": dict(Counter(i["issue_type"] for i in all_issues)),
    }
    return audit_summary, all_samples, all_issues


def write_issues_csv(issues: list[dict[str, Any]], out_csv: Path) -> None:
    """Write issues.csv with standard columns."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "split", "source", "issue_type", "decision", "reason"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in issues:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_audit(config: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    """Execute full data audit and write audit.json and issues.csv."""
    data_dir = ensure_dir(resolve_path(config["artifacts"]["data_dir"], root_dir))
    audit_summary, _, issues = scan_dataset_splits(config, root_dir)
    write_json(data_dir / "audit.json", audit_summary)
    write_issues_csv(issues, data_dir / "issues.csv")
    return audit_summary
