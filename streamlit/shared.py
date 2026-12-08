"""Shared paths, CSS, artifact loaders, and cached YOLO model for VisDrone Aerial Inspector."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_visdrone_class_maps, load_config, read_json


def resolve_artifact_path(raw_path: str | Path) -> Path:
    """Resolve paths relative to PROJECT_ROOT, stripping legacy 'outputs/' prefix."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    direct = PROJECT_ROOT / p
    if direct.exists():
        return direct
    parts = p.parts
    if parts and parts[0] == "outputs":
        if len(parts) >= 2 and parts[1] == "visualizations":
            fig_candidate = PROJECT_ROOT / "figures" / Path(*parts[2:])
            if fig_candidate.exists():
                return fig_candidate
        stripped = PROJECT_ROOT / Path(*parts[1:])
        if stripped.exists():
            return stripped
        return stripped
    return direct


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.35rem 0 1.2rem 0;
        }
        .info-pill {
            background: rgba(37, 99, 235, 0.22);
            border: 1px solid rgba(59, 130, 246, 0.40);
            color: #93C5FD;
            border-radius: 999px;
            padding: 0.22rem 0.78rem;
            font-size: 0.78rem;
            font-weight: 500;
        }
        .sidebar-badge {
            display: inline-block;
            background: rgba(30, 41, 59, 0.72);
            color: #7dd3fc;
            border: none;
            border-radius: 0.25rem;
            padding: 0.1rem 0.42rem;
            font-family: monospace;
            font-size: 0.82rem;
            margin-top: 0.1rem;
        }
        [data-testid="stMarkdownContainer"] code,
        .stMarkdown code {
            color: #7dd3fc !important;
            background: rgba(30, 41, 59, 0.72) !important;
            background-color: rgba(30, 41, 59, 0.72) !important;
            border: none !important;
            border-radius: 0.25rem !important;
        }
        div[data-testid="stMetric"] {
            background: rgba(22, 27, 38, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_project_config() -> dict[str, Any]:
    return load_config(PROJECT_ROOT / "configs" / "project.yaml")


@st.cache_data(show_spinner=False)
def load_protocol() -> dict[str, Any]:
    return read_json(PROJECT_ROOT / "artifacts" / "evaluation" / "protocol.json")


@st.cache_data(show_spinner=False)
def load_json_safe(rel_path: str) -> Any:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return {}
    return read_json(p)


@st.cache_data(show_spinner=False)
def load_csv_safe(rel_path: str) -> pd.DataFrame:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_resource(show_spinner="Memuat model YOLO11s...")
def load_cached_yolo() -> tuple[YOLO, dict[int, str], dict[int, int], str | int]:
    protocol = load_protocol()
    cfg = load_project_config()
    official_names, _, yolo_to_official = get_visdrone_class_maps(cfg)

    ckpt_path = resolve_artifact_path(protocol["checkpoint_path"])
    if not ckpt_path.exists():
        run_id = protocol.get("run_id", "baseline-01")
        ckpt_path = PROJECT_ROOT / "artifacts" / "runs" / run_id / "weights" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint YOLO tidak ditemukan: {ckpt_path}")

    device: str | int = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(ckpt_path))
    return model, official_names, yolo_to_official, device


@st.cache_data(show_spinner=False)
def load_examples_summary() -> list[dict[str, Any]]:
    data = load_json_safe("artifacts/evaluation/holdout/test-dev/examples_summary.json")
    return data if isinstance(data, list) else []
