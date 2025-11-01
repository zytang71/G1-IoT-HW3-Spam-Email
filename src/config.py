"""Utilities for loading project configuration from YAML files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


@dataclass
class Config:
    raw_data_dir: Path
    processed_data_dir: Path
    artifacts_dir: Path
    decisions_dir: Path
    dataset_url: str
    raw_filename: str
    column_names: list[str]
    test_size: float
    random_state: int
    stratify: bool
    feature_params: Dict[str, Any]
    model_params: Dict[str, Any]
    evaluation_params: Dict[str, Any]
    artifact_files: Dict[str, str]


def load_config(path: Optional[Path] = None) -> Config:
    """Load configuration from YAML and map relative paths to absolute Paths."""
    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle)

    paths_cfg = raw_cfg.get("paths", {})
    raw_data_dir = (PROJECT_ROOT / paths_cfg.get("raw_data_dir", "data/raw")).resolve()
    processed_data_dir = (PROJECT_ROOT / paths_cfg.get("processed_data_dir", "data/processed")).resolve()
    artifacts_dir = (PROJECT_ROOT / paths_cfg.get("artifacts_dir", "artifacts")).resolve()
    decisions_dir = (PROJECT_ROOT / paths_cfg.get("decisions_dir", "docs/decisions")).resolve()

    for directory in (raw_data_dir, processed_data_dir, artifacts_dir, decisions_dir):
        directory.mkdir(parents=True, exist_ok=True)

    data_cfg = raw_cfg.get("data", {})
    features_cfg = raw_cfg.get("features", {})
    model_cfg = raw_cfg.get("model", {})
    evaluation_cfg = raw_cfg.get("evaluation", {})
    artifacts_cfg = raw_cfg.get("artifacts", {})

    return Config(
        raw_data_dir=raw_data_dir,
        processed_data_dir=processed_data_dir,
        artifacts_dir=artifacts_dir,
        decisions_dir=decisions_dir,
        dataset_url=data_cfg.get("dataset_url"),
        raw_filename=data_cfg.get("raw_filename", "dataset.csv"),
        column_names=list(data_cfg.get("column_names", ["label", "message"])),
        test_size=float(data_cfg.get("test_size", 0.2)),
        random_state=int(data_cfg.get("random_state", 42)),
        stratify=bool(data_cfg.get("stratify", True)),
        feature_params=features_cfg,
        model_params=model_cfg,
        evaluation_params=evaluation_cfg,
        artifact_files=artifacts_cfg,
    )


__all__ = ["Config", "load_config", "PROJECT_ROOT", "DEFAULT_CONFIG_PATH"]
