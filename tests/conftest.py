from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.config import Config, load_config


def _create_sample_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(
        {
            "label": ["spam", "ham", "spam", "ham"],
            "message": [
                "WIN cash now!!!",
                "See you at lunch?",
                "URGENT call back",
                "Are we still on for tonight?",
            ],
        }
    )
    data.to_csv(path, index=False, header=False)


@pytest.fixture()
def base_config() -> Config:
    return load_config()


@pytest.fixture()
def temp_config(tmp_path, base_config: Config) -> Config:
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    artifacts_dir = tmp_path / "artifacts"
    decisions_dir = tmp_path / "docs" / "decisions"

    dataset_path = raw_dir / base_config.raw_filename
    _create_sample_dataset(dataset_path)

    for directory in (processed_dir, artifacts_dir, decisions_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model_params = dict(base_config.model_params)
    grid_cfg = dict(model_params.get("grid_search", {}))
    grid_cfg["enabled"] = False
    model_params["grid_search"] = grid_cfg

    return replace(
        base_config,
        raw_data_dir=raw_dir,
        processed_data_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        decisions_dir=decisions_dir,
        test_size=0.5,
        model_params=model_params,
    )


@pytest.fixture()
def temp_artifact_dir(temp_config: Config) -> Path:
    path = temp_config.artifacts_dir / "test_run"
    path.mkdir(parents=True, exist_ok=True)
    return path
