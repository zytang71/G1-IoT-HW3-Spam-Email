"""Evaluation helpers for turning metrics into persisted artefacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def save_metrics_json(metrics: Dict, destination: Path) -> Path:
    """Persist metrics as JSON on disk."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    return destination


def _format_metric(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def metrics_to_markdown(metrics: Dict) -> str:
    """Generate a human-readable Markdown report from metrics."""
    lines = ["# Evaluation Report", ""]
    summary_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "latency_ms",
        "latency_ms_per_sample",
    ]
    lines.append("## Summary Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    for key in summary_keys:
        if key in metrics:
            lines.append(f"| {key} | {_format_metric(metrics[key])} |")
    lines.append("")

    if "confusion_matrix" in metrics:
        lines.append("## Confusion Matrix")
        lines.append("")
        matrix = metrics["confusion_matrix"]
        lines.append("| | Predicted Ham | Predicted Spam |")
        lines.append("| --- | ---: | ---: |")
        if isinstance(matrix, list) and len(matrix) == 2:
            lines.append(f"| Actual Ham | {matrix[0][0]} | {matrix[0][1]} |")
            lines.append(f"| Actual Spam | {matrix[1][0]} | {matrix[1][1]} |")
        lines.append("")

    if "classification_report" in metrics:
        lines.append("## Classification Report")
        lines.append("")
        report = metrics["classification_report"]
        lines.append("| Label | Precision | Recall | F1 | Support |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for label, stats in report.items():
            if not isinstance(stats, dict) or "precision" not in stats:
                continue
            precision = _format_metric(stats.get("precision", 0.0))
            recall = _format_metric(stats.get("recall", 0.0))
            f1 = _format_metric(stats.get("f1-score", stats.get("f1", 0.0)))
            support = stats.get("support", 0)
            lines.append(f"| {label} | {precision} | {recall} | {f1} | {support} |")
        lines.append("")

    return "\n".join(lines)


def save_markdown_report(metrics: Dict, destination: Path) -> Path:
    """Persist a Markdown evaluation report."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(metrics_to_markdown(metrics), encoding="utf-8")
    return destination


__all__ = ["save_metrics_json", "save_markdown_report", "metrics_to_markdown"]
