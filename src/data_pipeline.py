"""Data ingestion and preprocessing utilities for the SMS spam dataset."""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from .config import Config

LOGGER = logging.getLogger(__name__)


@dataclass
class PreparedData:
    train_path: Path
    validation_path: Path


def _clean_text(text: str) -> str:
    """Normalize SMS text by lowering case and collapsing whitespace."""
    normalized = text.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def download_dataset(config: Config, force: bool = False, timeout: int = 30) -> Path:
    """Download the raw dataset if it has not been cached yet."""
    destination = config.raw_data_dir / config.raw_filename
    if destination.exists() and not force:
        LOGGER.info("Dataset already cached at %s", destination)
        return destination

    LOGGER.info("Downloading dataset from %s", config.dataset_url)
    response = requests.get(config.dataset_url, timeout=timeout)
    response.raise_for_status()
    destination.write_bytes(response.content)
    LOGGER.info("Saved dataset to %s", destination)
    return destination


def load_raw_dataframe(dataset_path: Path, column_names: Tuple[str, str]) -> pd.DataFrame:
    """Load the raw CSV dataset into a DataFrame with assigned column names."""
    dataframe = pd.read_csv(
        dataset_path,
        encoding="latin-1",
        names=list(column_names),
        quoting=csv.QUOTE_MINIMAL,
        sep=",",
        engine="python",
        on_bad_lines="skip",
    )
    return dataframe.dropna(subset=list(column_names))


def preprocess_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply text normalization and ensure label consistency."""
    df = dataframe.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).map(_clean_text)
    return df


def split_dataset(
    dataframe: pd.DataFrame,
    test_size: float,
    random_state: int,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train and validation sets with optional stratification."""
    stratify_labels = dataframe["label"] if stratify else None
    train_df, validation_df = train_test_split(
        dataframe,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True)


def save_processed_splits(config: Config, train_df: pd.DataFrame, validation_df: pd.DataFrame) -> PreparedData:
    """Persist processed train and validation splits to disk."""
    processed_dir = config.processed_data_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.csv"
    validation_path = processed_dir / "validation.csv"

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)

    LOGGER.info("Saved processed train split: %s", train_path)
    LOGGER.info("Saved processed validation split: %s", validation_path)

    return PreparedData(train_path=train_path, validation_path=validation_path)


def prepare_data(config: Config, force_download: bool = False) -> PreparedData:
    """Full pipeline: download (if needed), preprocess, split, and persist data."""
    dataset_path = download_dataset(config, force=force_download)
    LOGGER.info("Loading raw dataset from %s", dataset_path)
    raw_df = load_raw_dataframe(dataset_path, tuple(config.column_names))
    processed_df = preprocess_dataframe(raw_df)
    train_df, validation_df = split_dataset(
        processed_df,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=config.stratify,
    )
    return save_processed_splits(config, train_df, validation_df)


def load_processed_split(config: Config, split: str) -> pd.DataFrame:
    """Load a processed split by name (train or validation)."""
    path_map: Dict[str, Path] = {
        "train": config.processed_data_dir / "train.csv",
        "validation": config.processed_data_dir / "validation.csv",
    }
    try:
        split_path = path_map[split]
    except KeyError as exc:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {list(path_map)}") from exc

    if not split_path.exists():
        raise FileNotFoundError(f"Processed split not found at {split_path}. Run prepare-data first.")

    return pd.read_csv(split_path)


__all__ = [
    "PreparedData",
    "download_dataset",
    "load_raw_dataframe",
    "preprocess_dataframe",
    "split_dataset",
    "save_processed_splits",
    "prepare_data",
    "load_processed_split",
]
