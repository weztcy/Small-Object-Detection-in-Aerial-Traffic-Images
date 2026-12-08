"""Page 1: Ringkasan & Evaluasi Holdout (test-dev)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from shared import (
    PROJECT_ROOT,
    load_csv_safe,
    load_json_safe,
    load_protocol,
)


def render_page() -> None:
    protocol = load_protocol()
    tiling_name = str(protocol.get("selected_tiling", {}).get("name", "tile_640_ov20_nms50"))
    conf_op = float(protocol.get("selected_tiling", {}).get("conf_op", 0.25))
    op_iou = float(protocol.get("evaluator", {}).get("operating_point_iou", 0.50))

    st.markdown(
        "# Ringkasan Hasil & Evaluasi Holdout ( `test-dev` )"
    )
    st.markdown(
        f"""
        <div class="pill-row">
            <span class="info-pill">Baseline: yolo11s.pt</span>
            <span class="info-pill">Tiling Terpilih: {tiling_name}</span>
            <span class="info-pill">Operating Point: conf ≥ {conf_op:.2f}, IoU ≥ {op_iou:.1f}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    full_metrics = load_json_safe("artifacts/evaluation/holdout/test-dev/full_image/metrics.json")
    tiled_metrics = load_json_safe(f"artifacts/evaluation/holdout/test-dev/{tiling_name}/metrics.json")
    latency = load_json_safe("artifacts/evaluation/holdout/test-dev/latency_benchmark.json")
    val_cand = load_csv_safe("artifacts/evaluation/validation/val/candidates_comparison.csv")

    full_map50_95 = float(full_metrics.get("ap_50_95", 0.0)) * 100.0
    tiled_map50_95 = float(tiled_metrics.get("ap_50_95", 0.0)) * 100.0
    full_map50 = float(full_metrics.get("ap_50", 0.0)) * 100.0
    tiled_map50 = float(tiled_metrics.get("ap_50", 0.0)) * 100.0
    full_small_rec = float(full_metrics.get("slices", {}).get("small", {}).get("recall", 0.0)) * 100.0
    tiled_small_rec = float(tiled_metrics.get("slices", {}).get("small", {}).get("recall", 0.0)) * 100.0

    modes_lat = latency.get("modes", {})
    full_lat = float(modes_lat.get("full_image", {}).get("median_ms", 0.0))
    tiled_lat = float(modes_lat.get(tiling_name, {}).get("median_ms", 0.0))
    lat_ratio = (tiled_lat / full_lat) if full_lat > 0 else 1.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "mAP@0.50:0.95 (test-dev)",
        f"{tiled_map50_95:.2f}%",
        f"+{tiled_map50_95 - full_map50_95:.2f}% vs Utuh",
    )
    c2.metric(
        "mAP@0.50 (test-dev)",
        f"{tiled_map50:.2f}%",
        f"+{tiled_map50 - full_map50:.2f}% vs Utuh",
    )
    c3.metric(
        "Recall Objek Kecil (<32²)",
        f"{tiled_small_rec:.2f}%",
        f"+{tiled_small_rec - full_small_rec:.2f}% vs Utuh",
    )
    c4.metric(
        "Latensi Median (Tiling)",
        f"{tiled_lat:.1f} ms",
        f"{lat_ratio:.2f}x vs Utuh ({full_lat:.1f} ms)",
        delta_color="inverse",
    )

    st.markdown("### Kandidat Konfigurasi pada Validation ( `val` )")
    if not val_cand.empty:
        st.dataframe(val_cand, width="stretch", hide_index=True)

    st.markdown("### AP@0.50 & AP@0.50:0.95 per Kelas ( `test-dev` )")
    full_pc = load_csv_safe("artifacts/evaluation/holdout/test-dev/full_image/per_class.csv")
    tiled_pc = load_csv_safe(f"artifacts/evaluation/holdout/test-dev/{tiling_name}/per_class.csv")
    if not full_pc.empty and not tiled_pc.empty:
        merged_pc = pd.DataFrame(
            {
                "Kelas": full_pc["class_name"],
                "GT": full_pc["gt_count"].astype(int),
                "Utuh AP50 (%)": (full_pc["ap_50"] * 100.0).round(2),
                "Tiling AP50 (%)": (tiled_pc["ap_50"] * 100.0).round(2),
                "Utuh AP50:95 (%)": (full_pc["ap_50_95"] * 100.0).round(2),
                "Tiling AP50:95 (%)": (tiled_pc["ap_50_95"] * 100.0).round(2),
            }
        )
        st.dataframe(merged_pc, width="stretch", hide_index=True)

    st.markdown("### Recall Irisan Ukuran & Oklusi ( `test-dev` )")
    full_sl = load_csv_safe("artifacts/evaluation/holdout/test-dev/full_image/slices.csv")
    tiled_sl = load_csv_safe(f"artifacts/evaluation/holdout/test-dev/{tiling_name}/slices.csv")
    if not full_sl.empty and not tiled_sl.empty:
        merged_sl = pd.DataFrame(
            {
                "Irisan": full_sl["slice"],
                "Dukungan GT": full_sl["gt_support"].astype(int),
                "Utuh Hit": full_sl["matched"].astype(int),
                "Utuh Recall (%)": (full_sl["recall"] * 100.0).round(2),
                "Tiling Hit": tiled_sl["matched"].astype(int),
                "Tiling Recall (%)": (tiled_sl["recall"] * 100.0).round(2),
            }
        )
        st.dataframe(merged_sl, width="stretch", hide_index=True)

    st.markdown("### Galeri Visualisasi Evaluasi")
    fig_dir = PROJECT_ROOT / "figures"
    fig_names = [
        "01_class_distribution.png",
        "02_area_and_occlusion.png",
        "03_training_curves.png",
        "04_full_image_vs_tiling.png",
        "05_latency_comparison.png",
        "06_aerial_examples.png",
    ]
    for i in range(0, len(fig_names), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j < len(fig_names):
                fname = fig_names[i + j]
                fpath = fig_dir / fname
                with cols[j]:
                    if fpath.exists():
                        st.image(str(fpath), caption=fname, width="stretch")
