from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str | Path, root_dir: str | Path = ".") -> Path:
    """Resolve a relative path against project root."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return Path(root_dir) / p


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across random, numpy, and torch if available."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def write_json(path: str | Path, data: Any, indent: int = 2) -> None:
    """Write JSON file with UTF-8 encoding."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def read_json(path: str | Path) -> Any:
    """Read JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_system_inventory(root_dir: str | Path = ".") -> dict[str, Any]:
    """Collect Python, hardware, disk, and framework inventory."""
    import psutil

    disk = shutil.disk_usage(root_dir)
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "ultralytics_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass
    try:
        import ultralytics

        info["ultralytics_version"] = ultralytics.__version__
    except Exception:
        pass
    return info


def link_or_copy(src: Path, dst: Path) -> str:
    """Create symlink, hardlink, or fallback copy from src to dst without modifying src."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
        return "symlink"
    except OSError:
        try:
            os.link(src.resolve(), dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"


def get_visdrone_class_maps(config: dict[str, Any]) -> tuple[dict[int, str], dict[int, int], dict[int, int]]:
    """Return (official_id->name, official_id->yolo_idx, yolo_idx->official_id)."""
    raw_classes = config["data"]["classes"]
    official_names = {int(k): str(v) for k, v in raw_classes.items()}
    sorted_ids = sorted(official_names.keys())
    official_to_yolo = {oid: idx for idx, oid in enumerate(sorted_ids)}
    yolo_to_official = {idx: oid for oid, idx in official_to_yolo.items()}
    return official_names, official_to_yolo, yolo_to_official
