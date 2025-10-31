# Proposal: add-sms-spam-classifier

## Summary
Introduce the first production-ready SMS spam detection pipeline for the project. The change covers dataset ingestion from the Packt Cybersecurity SMS corpus, deterministic preprocessing, TF-IDF feature generation, and a baseline logistic regression model with standardized evaluation and persisted artifacts for reuse.

## Motivation
- We currently lack an automated way to classify spam vs ham SMS messages.
- Team members need a reproducible workflow aligned with the documented project conventions.
- Establishing a high-quality baseline enables future experiments (new models, feature engineering, model monitoring) to measure improvement against an agreed baseline.

## Goals
- Build a scripted pipeline that downloads/caches `sms_spam_no_header.csv`, cleans text, vectorizes messages, trains logistic regression, and stores the vectorizer/model/metrics under `artifacts/<timestamp>/`.
- Provide command-line entry points (direct scripts or `python -m`) so the pipeline can be triggered without notebooks.
- Achieve at least 95% F1-score on the validation split while keeping inference latency under 50 ms per sample on a single CPU core.
- Supply comprehensive automated tests (unit + integration) with ≥85% coverage, executed via `pytest --cov`.
- Document environment setup in `README.md` and `environment.yml` for the `IoT` conda environment.

## Non-Goals
- Training advanced models (e.g., transformers, ensembles) or deploying the classifier as a service.
- Building real-time ingestion or monitoring pipelines.
- Implementing active learning or human-in-the-loop review flows.
- Integrating MLflow experiment tracking beyond configuring placeholders.

## Proposed Changes
- **Data Pipeline (`src/data_pipeline.py`)**: Download, cache, and split the dataset with stratification, apply normalization (lowercasing, punctuation handling), and expose reusable functions.
- **Feature Engineering (`src/features.py`)**: Configure a TF-IDF vectorizer with English stopwords, character/word n-grams (tunable), and provide serialization helpers via `joblib`.
- **Model Training (`src/model.py`)**: Train a logistic regression classifier with `class_weight="balanced"`, hyperparameter tuning via `GridSearchCV`, deterministic seeding, and artifact persistence (model, vectorizer, metrics JSON).
- **Evaluation (`src/evaluate.py`)**: Generate metrics (precision, recall, F1, ROC-AUC, confusion matrix) and a markdown/JSON report saved under artifacts.
- **CLI Harness (`src/cli.py`)**: Offer commands (`prepare-data`, `train`, `evaluate`, `predict`) that wire the modules together.
- **Configuration**: Introduce `config/default.yaml` (or equivalent) capturing hyperparameters, file paths, random seeds, and environment-specific options.
- **Tooling**: Add `environment.yml`, `pyproject.toml` (black/isort/pytest config), and update the README with setup/run instructions.
- **Testing**: Implement unit tests for preprocessing, vectorization, model training (mocked), plus an integration test running the pipeline on a sample subset.

## Risks & Mitigations
- **Dataset availability**: External URL may become unreachable → add cached copy under `data/raw/` and document mirroring process.
- **Model drift**: Baseline metrics might degrade with future data → record metrics reports and configuration for comparison; set expectation for periodic retraining.
- **Performance regressions**: TF-IDF and logistic regression should stay fast, but large feature sets can bloat inference → enforce max feature size in config and measure latency.
- **Environment drift**: Conda `IoT` env must stay reproducible → lock package versions in `environment.yml` and validate with CI.

## Rollout & Validation
- Run the pipeline end-to-end in the `IoT` conda environment and capture artifacts/metrics in version control (tracked or referenced per policy).
- Validate using `pytest --cov=src --cov-fail-under=85`.
- Perform manual sanity checks on misclassified samples to ensure labels align with expectations.
- After approval, proceed with implementation tasks outlined below.

