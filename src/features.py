"""Feature engineering utilities centred on TF-IDF vectorization."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import Config


def build_vectorizer(config: Config) -> TfidfVectorizer:
    """Instantiate a TF-IDF vectorizer using parameters from the config."""
    params = config.feature_params
    ngram_range = params.get("ngram_range", [1, 1])
    if isinstance(ngram_range, Iterable) and not isinstance(ngram_range, tuple):
        ngram_range = tuple(ngram_range)  # type: ignore[assignment]
    return TfidfVectorizer(
        lowercase=params.get("lowercase", True),
        stop_words=params.get("stop_words"),
        ngram_range=ngram_range,  # type: ignore[arg-type]
        max_features=params.get("max_features"),
        norm=params.get("norm", "l2"),
        sublinear_tf=params.get("sublinear_tf", False),
    )


def fit_vectorizer(vectorizer: TfidfVectorizer, texts: Iterable[str]):
    """Fit the vectorizer on training texts and return the transformed matrix."""
    return vectorizer.fit_transform(texts)


def transform_texts(vectorizer: TfidfVectorizer, texts: Iterable[str]):
    """Transform texts using a previously-fitted vectorizer."""
    return vectorizer.transform(texts)


def save_vectorizer(vectorizer: TfidfVectorizer, path: Path) -> Path:
    """Persist the fitted vectorizer using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, path)
    return path


def load_vectorizer(path: Path) -> TfidfVectorizer:
    """Load a previously persisted vectorizer."""
    if not path.exists():
        raise FileNotFoundError(f"Vectorizer not found at {path}")
    vectorizer = joblib.load(path)
    if not isinstance(vectorizer, TfidfVectorizer):
        raise TypeError(f"Expected TfidfVectorizer, got {type(vectorizer)}")
    return vectorizer


__all__ = [
    "build_vectorizer",
    "fit_vectorizer",
    "transform_texts",
    "save_vectorizer",
    "load_vectorizer",
]
