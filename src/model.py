"""Model training, persistence, and evaluation utilities."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

from .config import Config


def _build_estimator(config: Config) -> LogisticRegression:
    params = config.model_params
    return LogisticRegression(
        class_weight=params.get("class_weight"),
        max_iter=params.get("max_iter", 1000),
        solver=params.get("solver", "liblinear"),
        C=params.get("C", 1.0),
        penalty=params.get("penalty", "l2"),
        random_state=params.get("random_state", config.random_state),
    )


def train_model(
    config: Config,
    features,
    labels,
) -> LogisticRegression:
    """Train a logistic regression classifier with optional grid search."""
    estimator = _build_estimator(config)
    grid_cfg = config.model_params.get("grid_search", {})
    if grid_cfg.get("enabled"):
        param_grid = grid_cfg.get("param_grid", {})
        if param_grid:
            search = GridSearchCV(
                estimator,
                param_grid=param_grid,
                cv=grid_cfg.get("cv", 5),
                n_jobs=grid_cfg.get("n_jobs", None),
                scoring=grid_cfg.get("scoring", "f1_weighted"),
            )
            search.fit(features, labels)
            return search.best_estimator_
    estimator.fit(features, labels)
    return estimator


def evaluate_model(
    model: LogisticRegression,
    features,
    labels,
    average: str = "weighted",
) -> Dict[str, Any]:
    """Compute metrics and diagnostic artefacts for the trained model."""
    start = time.perf_counter()
    predictions = model.predict(features)
    latency = (time.perf_counter() - start) * 1000.0
    latency_per_sample = latency / max(len(labels), 1)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(labels, predictions)),
    }

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average=average, zero_division=0
    )
    metrics.update(
        {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    )

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(features)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
        except (AttributeError, ValueError, IndexError):
            pass

    metrics["latency_ms"] = float(latency)
    metrics["latency_ms_per_sample"] = float(latency_per_sample)
    metrics["confusion_matrix"] = confusion_matrix(labels, predictions).tolist()
    metrics["classification_report"] = classification_report(labels, predictions, output_dict=True)
    return metrics


def save_model(model: LogisticRegression, path: Path) -> Path:
    """Persist trained model to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path) -> LogisticRegression:
    """Load a persisted logistic regression model."""
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}")
    model = joblib.load(path)
    if not isinstance(model, LogisticRegression):
        raise TypeError(f"Expected LogisticRegression, got {type(model)}")
    return model


def save_metrics(metrics: Dict[str, Any], path: Path) -> Path:
    """Persist evaluation metrics as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    return path


def load_metrics(path: Path) -> Dict[str, Any]:
    """Load metrics JSON from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Metrics not found at {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "train_model",
    "evaluate_model",
    "save_model",
    "load_model",
    "save_metrics",
    "load_metrics",
]
