"""Configuration loading and path resolution.

Large artefacts (models, caches, raw data) live under ``paths.store_root`` which is
deliberately OUTSIDE the OneDrive-synced project folder.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .utils.io import sha256_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(name: str = "default.yaml") -> dict[str, Any]:
    cfg = load_yaml(CONFIG_DIR / name)
    store = os.environ.get("HMG_STORE", cfg["paths"]["store_root"])
    cfg["paths"]["store_root"] = store
    return cfg


def load_assets() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "assets.yaml")


def store_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["store_root"]).joinpath(*parts)
    return p


def config_hash(section: Any) -> str:
    return sha256_text(section)[:16]
