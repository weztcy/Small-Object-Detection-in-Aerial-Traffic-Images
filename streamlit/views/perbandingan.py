"""Page 2: Perbandingan Gambar Utuh vs Tiling (Interactive ROI Zoom Inspection)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st

from shared import (
    load_examples_summary,
    load_project_config,
    load_protocol,
    resolve_artifact_path,
)
from src.tiling import load_image_bgr
from src.utils import get_visdrone_class_maps


def _draw_boxes(
    img_rgb: np.ndarray,
    preds: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
    pred_color: tuple[int, int, int],
    show_gt: bool,
    show_labels: bool,
    zoom_rect: tuple[int, int, int, int],
    id_to_name: dict[int, str],
) -> np.ndarray:
    canvas = img_rgb.copy()
    if show_gt:
        for b in gt_boxes:
            x1, y1, x2, y2 = int(round(b["x1"])), int(round(b["y1"])), int(round(b["x2"])), int(round(b["y2"]))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 197, 94), 1)

    for p in preds:
        x1, y1, x2, y2 = int(round(p["x1"])), int(round(p["y1"])), int(round(p["x2"])), int(round(p["y2"]))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), pred_color, 2)
        if show_labels:
            cid = int(p.get("category", 0))
            cname = id_to_name.get(cid, str(cid))
            sc = float(p.get("score", 0.0))
            cv2.putText(
                canvas,
                f"{cname} {sc:.2f}",
                (x1, max(12, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                pred_color,
                1,
                cv2.LINE_AA,
            )

    zx1, zy1, zx2, zy2 = zoom_rect
    cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), (250, 204, 21), 2)
    return canvas


def render_page() -> None:
    st.markdown("# Inspeksi Interaktif: Gambar Utuh vs Inferensi Berubin (Tiling)")

    examples = load_examples_summary()
    if not examples:
        st.warning("Data contoh `examples_summary.json` tidak ditemukan.")
        return

    cfg = load_project_config()
    protocol = load_protocol()
    official_names, _, _ = get_visdrone_class_maps(cfg)
    tiling_name = str(protocol.get("selected_tiling", {}).get("name", "tile_640_ov20_nms50"))
    all_class_names = [official_names[k] for k in sorted(official_names.keys())]
    name_to_id = {v: k for k, v in official_names.items()}

    image_ids = [str(ex["image_id"]) for ex in examples]
    c_img, c_conf, c_small = st.columns([2.2, 1.2, 1.1])
    with c_img:
        chosen_id = st.selectbox("Pilih Citra Udara ( `test-dev` )", options=image_ids, index=0)
    with c_conf:
        conf_thr = st.slider("Ambang Confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    with c_small:
        st.write("")
        focus_small = st.checkbox("Fokus Objek Kecil (<32×32 px²)", value=False)

    c_gt, c_lbl, c_cls = st.columns([1.1, 1.2, 1.8])
    with c_gt:
        show_gt = st.checkbox("Tampilkan Ground Truth (Hijau)", value=True)
    with c_lbl:
        show_labels = st.checkbox("Tampilkan Label Kelas & Skor", value=False)
    with c_cls:
        selected_classes = st.multiselect(
            "Filter Kelas",
            options=all_class_names,
            default=all_class_names,
        )

    rec = next((ex for ex in examples if str(ex["image_id"]) == chosen_id), examples[0])
    img_path = resolve_artifact_path(rec["image_path"])
    if not img_path.exists():
        st.error(f"Citra tidak ditemukan: {img_path}")
        return

    img_bgr = load_image_bgr(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    selected_cids = {name_to_id[name] for name in selected_classes if name in name_to_id}

    def _box_area(b: dict[str, Any]) -> float:
        if "area" in b:
            return float(b["area"])
        return max(0.0, float(b["x2"]) - float(b["x1"])) * max(0.0, float(b["y2"]) - float(b["y1"]))

    gt_filtered = [
        b
        for b in rec.get("gt_boxes", [])
        if int(b.get("category", 0)) in selected_cids and (not focus_small or _box_area(b) < 1024.0)
    ]
    full_filtered = [
        p
        for p in rec.get("full_preds", [])
        if float(p.get("score", 0.0)) >= conf_thr
        and int(p.get("category", 0)) in selected_cids
        and (not focus_small or _box_area(p) < 1024.0)
    ]
    tiled_filtered = [
        p
        for p in rec.get("tiled_preds", [])
        if float(p.get("score", 0.0)) >= conf_thr
        and int(p.get("category", 0)) in selected_cids
        and (not focus_small or _box_area(p) < 1024.0)
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Resolusi (px)", f"{w}×{h}")
    m2.metric("GT Terfilter", f"{len(gt_filtered):,}")
    m3.metric("Deteksi Gambar Utuh", f"{len(full_filtered):,}")
    diff = len(tiled_filtered) - len(full_filtered)
    m4.metric("Deteksi Tiling", f"{len(tiled_filtered):,}", f"{diff:+d} kotak")

    st.markdown("### Kontrol Perbesaran Area Padat (Zoom ROI)")
    zbox = rec.get("zoom_box", [max(0, w // 3), max(0, h // 4), min(w, w // 3 + 360), min(h, h // 4 + 360)])
    default_zx = int(max(0, min(w - 120, zbox[0])))
    default_zy = int(max(0, min(h - 120, zbox[1])))
    max_zoom_size = max(120, min(w, h))
    default_zsize = min(360, max_zoom_size)

    s1, s2, s3 = st.columns(3)
    with s1:
        zx1 = st.slider("Posisi X (kiri)", min_value=0, max_value=max(0, w - 120), value=default_zx, step=5)
    with s2:
        zy1 = st.slider("Posisi Y (atas)", min_value=0, max_value=max(0, h - 120), value=default_zy, step=5)
    with s3:
        zsize = st.slider("Ukuran Jendela Zoom (px)", min_value=120, max_value=max_zoom_size, value=default_zsize, step=20)

    zx2 = min(w, zx1 + zsize)
    zy2 = min(h, zy1 + zsize)
    zoom_rect = (zx1, zy1, zx2, zy2)

    full_canvas = _draw_boxes(
        img_rgb,
        full_filtered,
        gt_filtered,
        pred_color=(249, 115, 22),
        show_gt=show_gt,
        show_labels=show_labels,
        zoom_rect=zoom_rect,
        id_to_name=official_names,
    )
    tiled_canvas = _draw_boxes(
        img_rgb,
        tiled_filtered,
        gt_filtered,
        pred_color=(56, 189, 248),
        show_gt=show_gt,
        show_labels=show_labels,
        zoom_rect=zoom_rect,
        id_to_name=official_names,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.image(
            full_canvas,
            caption="Mode Gambar Utuh (Oranye = Prediksi, Hijau = GT, Kuning = ROI Zoom)",
            width="stretch",
        )
    with col_right:
        st.image(
            tiled_canvas,
            caption=f"Mode Tiling {tiling_name} (Biru = Prediksi, Hijau = GT, Kuning = ROI Zoom)",
            width="stretch",
        )

    st.markdown(f"### Tampilan Zoom [{zx1}:{zx2}, {zy1}:{zy2}]")
    zoom_full = full_canvas[zy1:zy2, zx1:zx2]
    zoom_tiled = tiled_canvas[zy1:zy2, zx1:zx2]

    z_left, z_right = st.columns(2)
    with z_left:
        st.image(zoom_full, caption="Zoom — Gambar Utuh", width="stretch")
    with z_right:
        st.image(zoom_tiled, caption="Zoom — Tiling", width="stretch")
