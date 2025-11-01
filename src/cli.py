"""Command-line interface wiring the SMS spam classification pipeline."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

from .config import Config, load_config
from .data_pipeline import PreparedData, load_processed_split, prepare_data
from .evaluate import save_markdown_report, save_metrics_json
from .features import build_vectorizer, fit_vectorizer, load_vectorizer, save_vectorizer, transform_texts
from .model import evaluate_model, load_model, save_metrics, save_model, train_model

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def _config_to_dict(config: Config) -> dict:
    data = asdict(config)
    converted = {}
    for key, value in data.items():
        if isinstance(value, Path):
            converted[key] = str(value)
        elif isinstance(value, list):
            converted[key] = value[:]
        else:
            converted[key] = value
    return converted


def _ensure_processed_data(config: Config, force: bool = False) -> PreparedData:
    processed_train = config.processed_data_dir / "train.csv"
    processed_val = config.processed_data_dir / "validation.csv"
    if force or not processed_train.exists() or not processed_val.exists():
        LOGGER.info("Preparing dataset (force=%s)", force)
        return prepare_data(config, force_download=force)
    LOGGER.info("Using cached processed dataset at %s", config.processed_data_dir)
    return PreparedData(train_path=processed_train, validation_path=processed_val)


def _resolve_artifact_dir(config: Config, explicit: Optional[Path] = None) -> Path:
    if explicit:
        path = explicit.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Specified artefacts directory does not exist: {path}")
        return path
    candidates = sorted([p for p in config.artifacts_dir.iterdir() if p.is_dir()], reverse=True)
    if not candidates:
        raise FileNotFoundError("No artefact directories found. Run the train command first.")
    return candidates[0]


def _create_artifact_dir(config: Config) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    destination = config.artifacts_dir / timestamp
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def cmd_prepare_data(args) -> None:
    config = load_config()
    force = bool(args.force)
    prepared = _ensure_processed_data(config, force=force)
    LOGGER.info("Train split cached at %s", prepared.train_path)
    LOGGER.info("Validation split cached at %s", prepared.validation_path)


def cmd_train(args) -> None:
    config = load_config()
    prepared = _ensure_processed_data(config, force=getattr(args, "force", False))

    train_df = load_processed_split(config, "train")
    validation_df = load_processed_split(config, "validation")

    vectorizer = build_vectorizer(config)
    X_train = fit_vectorizer(vectorizer, train_df["message"])
    X_val = transform_texts(vectorizer, validation_df["message"])

    model = train_model(config, X_train, train_df["label"])
    metrics = evaluate_model(model, X_val, validation_df["label"], average=config.evaluation_params.get("average", "weighted"))

    artefacts_dir = _create_artifact_dir(config)
    vectorizer_path = artefacts_dir / config.artifact_files.get("vectorizer_filename", "vectorizer.joblib")
    model_path = artefacts_dir / config.artifact_files.get("model_filename", "model.joblib")
    metrics_path = artefacts_dir / config.artifact_files.get("metrics_filename", "metrics.json")
    report_path = artefacts_dir / config.artifact_files.get("report_filename", "report.md")
    config_path = artefacts_dir / config.artifact_files.get("config_filename", "config.json")

    save_vectorizer(vectorizer, vectorizer_path)
    save_model(model, model_path)
    save_metrics(metrics, metrics_path)
    save_markdown_report(metrics, report_path)
    config_snapshot = _config_to_dict(config)
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config_snapshot, handle, indent=2, sort_keys=True)

    LOGGER.info("Training complete. Artefacts stored in %s", artefacts_dir)


def cmd_evaluate(args) -> None:
    config = load_config()
    artefact_dir = _resolve_artifact_dir(config, explicit=getattr(args, "artifacts", None))

    vectorizer_path = artefact_dir / config.artifact_files.get("vectorizer_filename", "vectorizer.joblib")
    model_path = artefact_dir / config.artifact_files.get("model_filename", "model.joblib")
    metrics_path = artefact_dir / config.artifact_files.get("metrics_filename", "metrics.json")
    report_path = artefact_dir / config.artifact_files.get("report_filename", "report.md")

    vectorizer = load_vectorizer(vectorizer_path)
    model = load_model(model_path)

    validation_df = load_processed_split(config, "validation")
    features = transform_texts(vectorizer, validation_df["message"])
    metrics = evaluate_model(model, features, validation_df["label"], average=config.evaluation_params.get("average", "weighted"))

    save_metrics_json(metrics, metrics_path)
    save_markdown_report(metrics, report_path)
    LOGGER.info("Evaluation report updated at %s", report_path)


def _predict_texts(texts: Iterable[str], artefact_dir: Path, config: Config) -> List[str]:
    vectorizer_path = artefact_dir / config.artifact_files.get("vectorizer_filename", "vectorizer.joblib")
    model_path = artefact_dir / config.artifact_files.get("model_filename", "model.joblib")
    vectorizer = load_vectorizer(vectorizer_path)
    model = load_model(model_path)
    features = transform_texts(vectorizer, texts)
    return model.predict(features).tolist()


def cmd_predict(args) -> None:
    config = load_config()
    artefact_dir = _resolve_artifact_dir(config, explicit=getattr(args, "artifacts", None))

    texts: List[str] = []
    if args.text:
        texts.append(" ".join(args.text))
    if args.batch_file:
        batch_path = Path(args.batch_file)
        if not batch_path.exists():
            raise FileNotFoundError(f"Batch file not found: {batch_path}")
        with batch_path.open("r", encoding="utf-8") as handle:
            texts.extend([line.strip() for line in handle if line.strip()])

    if not texts:
        raise ValueError("Provide --text or --batch-file for predictions")

    predictions = _predict_texts(texts, artefact_dir, config)
    for raw, pred in zip(texts, predictions):
        LOGGER.info("%s => %s", raw, pred)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SMS spam classifier CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data", help="Download and preprocess the dataset")
    prepare.add_argument("--force", action="store_true", help="Force re-download and preprocessing")
    prepare.set_defaults(func=cmd_prepare_data)

    train = subparsers.add_parser("train", help="Train the logistic regression model")
    train.add_argument("--force", action="store_true", help="Force data regeneration before training")
    train.set_defaults(func=cmd_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate the latest or specified model")
    evaluate.add_argument("--artifacts", type=Path, help="Path to the artefacts directory to evaluate")
    evaluate.set_defaults(func=cmd_evaluate)

    predict = subparsers.add_parser("predict", help="Predict labels for input text")
    predict.add_argument("--text", nargs=argparse.REMAINDER, help="Text to classify (quoted)")
    predict.add_argument("--batch-file", type=Path, help="File containing one message per line")
    predict.add_argument("--artifacts", type=Path, help="Path to artefacts directory to use")
    predict.set_defaults(func=cmd_predict)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
