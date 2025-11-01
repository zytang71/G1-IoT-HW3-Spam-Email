# Project Context

## Purpose
Build an end-to-end SMS spam classification system that ingests the public dataset at `https://raw.githubusercontent.com/PacktPublishing/Hands-On-Artificial-Intelligence-for-Cybersecurity/refs/heads/master/Chapter03/datasets/sms_spam_no_header.csv`, cleans and vectorizes the messages, trains a logistic regression model, and exposes repeatable evaluation so future iterations can compare against a shared baseline.

## Tech Stack
- Python 3.11 (core language)
- pandas for tabular data ingestion and preprocessing
- scikit-learn for feature extraction (`TfidfVectorizer`) and logistic regression modelling
- numpy for numerical utilities
- matplotlib / seaborn for exploratory visualizations when needed
- Streamlit + Altair for interactive dashboards and visual summaries of model performance
- Jupyter notebooks (optional) for exploratory analysis; production code lives in modules under `src/`

## Project Conventions

### Code Style
Follow PEP 8 naming and layout. Run `black` for formatting and `isort` for imports before committing. Prefer type hints on public functions and dataclasses for structured configuration. Keep notebooks synced by exporting core logic into importable Python modules; notebooks should only orchestrate and visualize.

### Architecture Patterns
Organize code into layered modules:
- `src/data_pipeline.py` handles download, caching, and preprocessing (stop-word removal, lowercasing, splitting).
- `src/features.py` encapsulates vectorizer creation and persistence.
- `src/model.py` defines training, hyperparameter tuning, and serialization of the logistic regression classifier.
- `src/evaluate.py` standardizes metrics (precision, recall, F1, confusion matrix) and report generation.
Use dependency injection for components that read external resources so tests can pass mocks. Keep all artifacts (vectorizer, model, metrics report) under `artifacts/` with timestamped subfolders for traceability.

### Testing Strategy
Adopt `pytest` with coverage enforcement (`pytest --cov=src --cov-fail-under=85`). Include unit tests for preprocessing edge cases, feature generation, and metric calculations, plus integration tests that run the training pipeline on a trimmed sample (~200 rows) to keep CI fast. When introducing new data transformations, add regression tests using fixtures stored under `tests/data/`.

### Git Workflow
Use a trunk-based flow with feature branches named `feature/<short-goal>` or `chore/<task>`. Rebase onto `main` before merging. Follow Conventional Commit prefixes (`feat:`, `fix:`, `chore:`, `test:`) so changelog generation stays consistent. Require PR reviews for all merges and ensure CI (lint + tests) passes before approval.

## Domain Context
Spam detection relies on catching high-variance language (e.g., promotions, phishing phrases) while minimizing false positives on genuine messages. The dataset is SMS-based, so tokenization should respect short-text patterns (no stemming by default; keep numbers and punctuation that may signal spam). Track class imbalance—it skews toward ham—so use stratified splits and consider `class_weight="balanced"` in logistic regression. Regulatory note: treat sample messages as potentially sensitive; avoid logging full bodies outside debugging.

## Important Constraints
- Keep the training pipeline deterministic by seeding randomness (`numpy`, `scikit-learn`, `random`) and recording configuration in `artifacts/<run>/config.json`.
- Ensure reproducibility on developer machines without network access by caching the CSV locally once downloaded.
- Maintain model latency under 50 ms per prediction on commodity hardware (single CPU core) to support real-time classification use cases.
- Document any third-party text pre-processing additions in `docs/decisions/` using lightweight ADRs.
- Conda environment: all development and execution assumes the `IoT` conda env; update `environment.yml` and `README` whenever dependencies shift to keep that environment reproducible.

## External Dependencies
- Source dataset: `sms_spam_no_header.csv` hosted on GitHub (mirror locally in `data/raw/`).
- Python packages: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `black`, `isort`, `pytest`, `pytest-cov`.
- Optional: `joblib` for model/vectorizer persistence, `mlflow` (future) for experiment tracking if the team decides to expand tracking capabilities.
