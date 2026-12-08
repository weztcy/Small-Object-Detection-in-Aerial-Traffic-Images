"""Page 3: Uji Inferensi & Validasi Input CLI/Model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from shared import (
    PROJECT_ROOT,
    load_cached_yolo,
    load_protocol,
    resolve_artifact_path,
)
from src.data_audit import IMAGE_EXTS
from src.tiling import load_image_bgr, predict_full_image, predict_tiled


def _decode_uploaded_bgr(file_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def render_page() -> None:
    st.markdown("# Uji Inferensi & Validasi Input CLI/Model")
    st.markdown(
        "Halaman ini menjalankan fungsi inferensi terverifikasi yang sama dengan CLI "
        "( `predict_full_image` & `predict_tiled` ) untuk menguji input valid, "
        "input rusak/tidak didukung, serta kondisi deteksi kosong."
    )

    protocol = load_protocol()
    source_type = st.radio(
        "Sumber Input",
        options=["Unggah Gambar", "Path Lokal Proyek"],
        index=1,
        horizontal=True,
    )
    mode_choice = st.selectbox(
        "Mode Inferensi",
        options=["Tiling (Rekomendasi)", "Gambar Utuh"],
        index=0,
    )
    conf_thr = st.slider(
        "Confidence Threshold Uji",
        min_value=0.05,
        max_value=1.00,
        value=float(protocol.get("selected_tiling", {}).get("conf_op", 0.25)),
        step=0.05,
    )

    img_bgr: np.ndarray | None = None
    input_label = ""

    if source_type == "Unggah Gambar":
        uploaded = st.file_uploader(
            "Unggah Citra Udara (JPG, PNG, BMP, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded is None:
            st.info("Unggah gambar untuk menjalankan inferensi.")
            return
        input_label = uploaded.name
        img_bgr = _decode_uploaded_bgr(uploaded.getvalue())
        if img_bgr is None:
            st.error(f"Gagal mendekode gambar unggahan (file rusak): {uploaded.name}")
            return
    else:
        default_rel = "dataset/raw/VisDrone2019-DET-val/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg"
        path_text = st.text_input("Path Relatif / Absolut", value=default_rel)
        if not path_text.strip():
            st.warning("Masukkan path citra untuk menjalankan inferensi.")
            return
        resolved = resolve_artifact_path(path_text.strip())
        input_label = path_text.strip()
        if not resolved.exists():
            st.error(f"Path input tidak ditemukan: {resolved}")
            return
        if resolved.suffix.lower() not in IMAGE_EXTS:
            st.error(f"Ekstensi file tidak didukung: {resolved.suffix or '(tanpa ekstensi)'}")
            return
        try:
            img_bgr = load_image_bgr(resolved)
        except Exception as exc:
            st.error(f"File citra rusak atau tidak dapat dibaca: {exc}")
            return

    model, official_names, yolo_to_official, device = load_cached_yolo()
    is_tiled = mode_choice.startswith("Tiling")

    if is_tiled:
        mode_cfg = protocol["selected_tiling"]
        preds, timing = predict_tiled(
            model=model,
            img_bgr=img_bgr,
            yolo_to_official=yolo_to_official,
            tile_size=int(mode_cfg["tile_size"]),
            overlap=float(mode_cfg["overlap"]),
            imgsz=int(mode_cfg["imgsz"]),
            conf=conf_thr,
            tile_nms_iou=float(mode_cfg["tile_nms_iou"]),
            merge_nms_iou=float(mode_cfg["merge_nms_iou"]),
            max_det=int(mode_cfg["max_det"]),
            device=device,
            half=False,
        )
        mode_label = str(mode_cfg.get("name", "tiled"))
    else:
        mode_cfg = protocol["full_image"]
        preds, timing = predict_full_image(
            model=model,
            img_bgr=img_bgr,
            yolo_to_official=yolo_to_official,
            imgsz=int(mode_cfg["imgsz"]),
            conf=conf_thr,
            nms_iou=float(mode_cfg["nms_iou"]),
            max_det=int(mode_cfg["max_det"]),
            device=device,
            half=False,
        )
        mode_label = "full_image"

    device_label = "GPU" if device != "cpu" else "CPU lokal"
    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Deteksi", f"{len(preds)}")
    m2.metric(f"Waktu Inferensi ({device_label})", f"{timing['total_ms']:.1f} ms")
    m3.metric("Jumlah Tile", f"{int(timing['num_tiles'])}")

    overlay_bgr = img_bgr.copy()
    json_boxes: list[dict[str, Any]] = []
    for p in preds:
        cid = int(p["category"])
        cname = official_names.get(cid, str(cid))
        x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
        sc = float(p["score"])
        json_boxes.append(
            {
                "category_id": cid,
                "category_name": cname,
                "confidence": round(sc, 6),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "bbox_ltwh": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            }
        )
        cv2.rectangle(overlay_bgr, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (233, 165, 14), 2)
        cv2.putText(
            overlay_bgr,
            f"{cname} {sc:.2f}",
            (int(round(x1)), max(12, int(round(y1)) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (233, 165, 14),
            1,
            cv2.LINE_AA,
        )

    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    st.image(overlay_rgb, caption="Hasil Overlay Inferensi", width="stretch")

    if len(preds) == 0:
        st.info("Tidak ada objek terdeteksi pada threshold confidence saat ini (empty detection).")

    h, w = img_bgr.shape[:2]
    payload = {
        "input_path": input_label,
        "image_width": w,
        "image_height": h,
        "inference_mode": mode_label,
        "is_tiled": is_tiled,
        "count": len(json_boxes),
        "timing_ms": {k: round(float(v), 3) for k, v in timing.items()},
        "boxes": json_boxes,
    }
    with st.expander("Lihat Keluaran JSON Terstruktur", expanded=False):
        st.json(payload)
