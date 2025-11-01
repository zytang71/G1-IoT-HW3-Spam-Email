"""Streamlit app for demonstrating the SMS spam classifier."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from src.config import Config, load_config
from src.evaluate import metrics_to_markdown
from src.features import load_vectorizer, transform_texts
from src.model import load_metrics, load_model
from sklearn.metrics import auc, precision_recall_curve, roc_curve

st.set_page_config(page_title="SMS Spam Classifier", layout="wide")


def _list_artifact_dirs(config: Config) -> List[Path]:
    if not config.artifacts_dir.exists():
        return []
    return sorted([p for p in config.artifacts_dir.iterdir() if p.is_dir()], reverse=True)


def _load_metrics(artifact_dir: Path, config: Config) -> Dict:
    metrics_path = artifact_dir / config.artifact_files.get("metrics_filename", "metrics.json")
    if metrics_path.exists():
        try:
            return load_metrics(metrics_path)
        except json.JSONDecodeError:
            st.warning(f"Metrics file at {metrics_path} is not valid JSON.")
    report_path = artifact_dir / config.artifact_files.get("report_filename", "report.md")
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    return {}


def _load_vectorizer_and_model(artifact_dir: Path, config: Config):
    vectorizer_path = artifact_dir / config.artifact_files.get("vectorizer_filename", "vectorizer.joblib")
    model_path = artifact_dir / config.artifact_files.get("model_filename", "model.joblib")
    vectorizer = load_vectorizer(vectorizer_path)
    model = load_model(model_path)
    return vectorizer, model


def _ensure_sample_messages() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "message": [
                "Congratulations! You've won a free ticket. Call now!",
                "Hey, are we still meeting later tonight?",
                "URGENT! Your account has been compromised. Reset now!",
                "Lunch at 1pm works for me.",
            ]
        }
    )


def _predict_samples(samples: pd.DataFrame, vectorizer, model) -> pd.DataFrame:
    features = transform_texts(vectorizer, samples["message"].tolist())
    predictions = model.predict(features)
    probability = None
    if hasattr(model, "predict_proba"):
        try:
            probability = model.predict_proba(features)[:, 1]
        except Exception:  # pragma: no cover - guardrail for unexpected estimator behaviour
            probability = None
    samples = samples.copy()
    samples["prediction"] = predictions
    if probability is not None:
        samples["spam_probability"] = probability
    return samples


def _load_processed_messages(config: Config) -> pd.DataFrame:
    candidates = [
        config.processed_data_dir / "train.csv",
        config.processed_data_dir / "validation.csv",
    ]
    frames = []
    for path in candidates:
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    if "label" in combined.columns:
        combined["label"] = combined["label"].astype(str)
    return combined


def _load_validation_messages(config: Config) -> pd.DataFrame:
    validation_path = config.processed_data_dir / "validation.csv"
    if not validation_path.exists():
        return pd.DataFrame()
    return pd.read_csv(validation_path)


def _build_class_distribution_chart(messages: pd.DataFrame) -> Optional[alt.Chart]:
    if messages.empty or "label" not in messages.columns:
        return None
    distribution = (
        messages["label"]
        .value_counts()
        .rename_axis("label")
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    distribution["percentage"] = distribution["count"] / distribution["count"].sum()
    chart = (
        alt.Chart(distribution)
        .mark_bar(color="#1f77b4")
        .encode(
            x=alt.X("label:N", title="Class"),
            y=alt.Y("count:Q", title="Message Count"),
            tooltip=[
                alt.Tooltip("label:N", title="Class"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("percentage:Q", title="Share", format=".1%"),
            ],
        )
    )
    text = chart.mark_text(align="center", baseline="bottom", dy=-4).encode(
        text=alt.Text("percentage:Q", format=".1%")
    )
    return chart + text


def _compute_top_tokens(model, vectorizer, top_n: int = 15) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_
    classes = model.classes_

    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)
    if len(classes) == 2 and coefficients.shape[0] == 1:
        # Binary classification: single row corresponds to positive class (classes_[1])
        pos_class = classes[1]
        neg_class = classes[0]
        weights = coefficients[0]
        positive_df = pd.DataFrame(
            {"token": feature_names, "weight": weights}
        ).sort_values("weight", ascending=False)
        negative_df = pd.DataFrame(
            {"token": feature_names, "weight": weights}
        ).sort_values("weight", ascending=True)
        positive_df = positive_df.head(top_n).assign(class_label=pos_class)
        negative_df = negative_df.head(top_n).assign(class_label=neg_class, weight=lambda df: df["weight"].abs())
        return positive_df, negative_df

    # Multiclass fallback: take absolute largest weights per class
    frames = []
    for idx, class_name in enumerate(classes):
        class_df = pd.DataFrame(
            {"token": feature_names, "weight": coefficients[idx]}
        ).sort_values("weight", ascending=False).head(top_n)
        class_df = class_df.assign(class_label=class_name)
        frames.append(class_df)
    positive_df = pd.concat(frames, ignore_index=True)
    return positive_df, pd.DataFrame()


def _render_top_tokens_charts(model, vectorizer) -> None:
    positive_df, negative_df = _compute_top_tokens(model, vectorizer)
    if positive_df.empty and negative_df.empty:
        st.info("Unable to compute token importances for this model configuration.")
        return

    st.subheader("Top Tokens by Class")
    charts = []
    for df in (positive_df, negative_df):
        if df.empty:
            continue
        class_name = df["class_label"].iloc[0]
        chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("weight:Q", title="Weight"),
                y=alt.Y("token:N", sort="-x", title="Token"),
                tooltip=[
                    alt.Tooltip("token:N", title="Token"),
                    alt.Tooltip("weight:Q", format=".4f"),
                ],
            )
            .properties(title=f"{class_name} indicators")
        )
        charts.append(chart)
    if charts:
        st.altair_chart(alt.vconcat(*charts).resolve_scale(x="shared"), use_container_width=True)


def _compute_curve_data(model, vectorizer, validation_df: pd.DataFrame) -> Optional[Dict[str, object]]:
    if validation_df.empty or "label" not in validation_df.columns:
        return None
    if not hasattr(model, "predict_proba"):
        return None
    if len(model.classes_) < 2:
        return None

    positive_index = 1 if len(model.classes_) > 1 else 0
    positive_label = model.classes_[positive_index]

    labels = validation_df["label"].astype(str)
    if "message" not in validation_df.columns:
        return None

    features = transform_texts(vectorizer, validation_df["message"].astype(str))
    probabilities = model.predict_proba(features)[:, positive_index]
    y_true = (labels == positive_label).astype(int)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)

    roc_auc_value = auc(fpr, tpr)
    pr_auc_value = auc(recall, precision)

    roc_df = pd.DataFrame(
        {"false_positive_rate": fpr, "true_positive_rate": tpr}
    )
    pr_df = pd.DataFrame({"recall": recall, "precision": precision})

    return {
        "roc": roc_df,
        "pr": pr_df,
        "roc_auc": roc_auc_value,
        "pr_auc": pr_auc_value,
        "positive_label": positive_label,
    }



def _render_metrics(metrics: Dict) -> None:
    if not metrics:
        st.info("No metrics found for the selected artefact. Train the model first.")
        return

    summary_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    summary_data = [
        {"metric": key.title(), "value": float(metrics.get(key, 0.0) or 0.0)}
        for key in summary_keys
        if isinstance(metrics.get(key), (int, float))
    ]
    cols = st.columns(len(summary_keys))
    for col, metric_key in zip(cols, summary_keys):
        value = metrics.get(metric_key)
        display_value = f"{value:.4f}" if isinstance(value, (int, float)) else value
        with col:
            st.metric(metric_key.title(), display_value)

    if summary_data:
        st.subheader("Model Performance")
        summary_df = pd.DataFrame(summary_data)
        bar_chart = (
            alt.Chart(summary_df)
            .mark_bar(color="#1f77b4")
            .encode(
                x=alt.X("metric", sort=None, title="Metric"),
                y=alt.Y("value", scale=alt.Scale(domain=[0, 1]), title="Score"),
                tooltip=[alt.Tooltip("value:Q", format=".3f")],
            )
        )
        text_overlay = bar_chart.mark_text(align="center", baseline="bottom", dy=-4).encode(
            text=alt.Text("value:Q", format=".3f")
        )
        st.altair_chart(bar_chart + text_overlay, use_container_width=True)
        summary_table = summary_df.set_index("metric")
        st.table(summary_table.style.format({"value": "{:.4f}"}))

    col_left, col_right = st.columns(2)
    with col_left:
        if "confusion_matrix" in metrics:
            cm = metrics["confusion_matrix"]
            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(
                cm,
                columns=["Predicted Ham", "Predicted Spam"],
                index=["Actual Ham", "Actual Spam"],
            ).reset_index(names="Actual")
            heatmap = (
                alt.Chart(cm_df.melt("Actual", var_name="Predicted", value_name="count"))
                .mark_rect()
                .encode(
                    x="Predicted:O",
                    y="Actual:O",
                    color=alt.Color("count:Q", scale=alt.Scale(scheme="blues")),
                    tooltip=["Actual", "Predicted", "count"],
                )
            )
            st.altair_chart(heatmap, use_container_width=True)

    with col_right:
        if "classification_report" in metrics:
            st.subheader("Per-Class Metrics")
            report = metrics["classification_report"]
            rows = []
            for label, stats in report.items():
                if not isinstance(stats, dict) or "precision" not in stats:
                    continue
                rows.append(
                    {
                        "label": label,
                        "metric": "precision",
                        "value": float(stats.get("precision") or 0.0),
                    }
                )
                rows.append(
                    {
                        "label": label,
                        "metric": "recall",
                        "value": float(stats.get("recall") or 0.0),
                    }
                )
                rows.append(
                    {
                        "label": label,
                        "metric": "f1",
                        "value": float(stats.get("f1-score", stats.get("f1", 0.0)) or 0.0),
                    }
                )
            if rows:
                report_df = pd.DataFrame(rows)
                class_chart = (
                    alt.Chart(report_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("metric:N", title="Metric"),
                        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1])),
                        color="metric:N",
                        column=alt.Column("label:N", title="Label"),
                        tooltip=["label", "metric", alt.Tooltip("value:Q", format=".3f")],
                    )
                )
                st.altair_chart(class_chart, use_container_width=True)

    st.markdown("---")
    st.markdown(metrics_to_markdown(metrics))


def main() -> None:
    st.title("SMS Spam Classifier Demo")
    st.caption("Interactive demo inspired by https://2025spamemail.streamlit.app/")

    config = load_config()
    artifact_dirs = _list_artifact_dirs(config)

    if not artifact_dirs:
        st.warning("No artefacts found. Run the training pipeline before launching the demo.")
        return

    artifact_labels = [f"{path.name}" for path in artifact_dirs]
    selected_label = st.sidebar.selectbox("Select artefact run", artifact_labels)
    selected_dir = artifact_dirs[artifact_labels.index(selected_label)]

    st.sidebar.markdown("### Run Metadata")
    st.sidebar.write(selected_dir)

    with st.sidebar.expander("Configuration", expanded=False):
        config_json_path = selected_dir / config.artifact_files.get("config_filename", "config.json")
        if config_json_path.exists():
            st.json(json.loads(config_json_path.read_text(encoding="utf-8")))
        else:
            st.info("Config snapshot not found for this run.")

    messages_df = _load_processed_messages(config)
    if not messages_df.empty:
        st.subheader("Class Distribution")
        distribution_chart = _build_class_distribution_chart(messages_df)
        if distribution_chart is not None:
            st.altair_chart(distribution_chart, use_container_width=True)

    vectorizer, model = _load_vectorizer_and_model(selected_dir, config)
    metrics = _load_metrics(selected_dir, config)
    _render_metrics(metrics)

    _render_top_tokens_charts(model, vectorizer)

    validation_df = _load_validation_messages(config)
    curve_payload = _compute_curve_data(model, vectorizer, validation_df)
    if curve_payload:
        st.subheader(
            f"ROC Curve (positive='{curve_payload['positive_label']}', AUC={curve_payload['roc_auc']:.3f})"
        )
        roc_chart = (
            alt.Chart(curve_payload["roc"])
            .mark_line(color="#d62728")
            .encode(
                x=alt.X("false_positive_rate:Q", title="False Positive Rate"),
                y=alt.Y("true_positive_rate:Q", title="True Positive Rate"),
            )
        )
        diagonal = (
            alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
            .mark_line(color="gray", strokeDash=[4, 4])
            .encode(x="x:Q", y="y:Q")
        )
        st.altair_chart(roc_chart + diagonal, use_container_width=True)

        st.subheader(
            f"Precision-Recall Curve (positive='{curve_payload['positive_label']}', AUC={curve_payload['pr_auc']:.3f})"
        )
        pr_chart = (
            alt.Chart(curve_payload["pr"])
            .mark_line(color="#1f77b4")
            .encode(
                x=alt.X("recall:Q", title="Recall"),
                y=alt.Y("precision:Q", title="Precision"),
            )
        )
        st.altair_chart(pr_chart, use_container_width=True)

    samples = _ensure_sample_messages()
    sample_results = _predict_samples(samples, vectorizer, model)
    st.subheader("Sample Predictions")
    st.dataframe(sample_results, use_container_width=True)


if __name__ == "__main__":
    main()
