"""Streamlit entrypoint for VisDrone Aerial Inspector."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STREAMLIT_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(STREAMLIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

st.set_page_config(
    page_title="VisDrone Aerial Inspector",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from shared import inject_custom_css, load_protocol
from views.perbandingan import render_page as render_perbandingan
from views.ringkasan import render_page as render_ringkasan
from views.uji_inferensi import render_page as render_uji_inferensi

inject_custom_css()
protocol = load_protocol()
run_id = str(protocol.get("run_id", "baseline-01"))
tiling_name = str(protocol.get("selected_tiling", {}).get("name", "tile_640_ov20_nms50"))

with st.sidebar:
    st.markdown("## 🛰️ VisDrone Aerial Inspector")
    st.caption("Small Object Detection in Aerial Traffic Images")
    page = st.radio(
        "Navigasi Halaman",
        options=[
            "1. Ringkasan & Evaluasi",
            "2. Perbandingan Gambar Utuh vs Tiling",
            "3. Uji Inferensi & Validasi Input",
        ],
        index=0,
    )
    st.divider()
    st.markdown(f"**Run ID:** <span class='sidebar-badge'>{run_id}</span>", unsafe_allow_html=True)
    st.write("")
    st.markdown("**Mode Rekomendasi:**")
    st.markdown(f"<span class='sidebar-badge'>{tiling_name}</span>", unsafe_allow_html=True)
    st.write("")
    st.markdown("**Ambang Objek Kecil:** <span class='sidebar-badge'>< 1024 px²</span>", unsafe_allow_html=True)
    st.caption("(32×32)")

if page.startswith("1."):
    render_ringkasan()
elif page.startswith("2."):
    render_perbandingan()
else:
    render_uji_inferensi()
