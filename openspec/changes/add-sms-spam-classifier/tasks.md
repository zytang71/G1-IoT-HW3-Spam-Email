# Tasks: add-sms-spam-classifier

## 1. Environment & Tooling
- [ ] 1.1 Capture the `IoT` conda environment in `environment.yml` with pinned versions.
- [ ] 1.2 Add `pyproject.toml` (or equivalent) configuring `black`, `isort`, `pytest`, and coverage thresholds.
- [ ] 1.3 Update `README.md` with environment setup, dataset caching instructions, and pipeline usage.

## 2. Data Handling
- [ ] 2.1 Implement `src/data_pipeline.py` with download, caching, preprocessing, and stratified splitting utilities.
- [ ] 2.2 Store raw/processed data in `data/raw/` and `data/processed/`, ensuring re-runs reuse cached files.

## 3. Features & Model
- [ ] 3.1 Implement `src/features.py` encapsulating TF-IDF vectorizer creation, fitting, and persistence.
- [ ] 3.2 Implement `src/model.py` with logistic regression training, optional hyperparameter tuning, and artifact exports.
- [ ] 3.3 Persist model/vectorizer/metrics under `artifacts/<timestamp>/` with accompanying `config.json`.

## 4. Evaluation & CLI
- [ ] 4.1 Implement `src/evaluate.py` to compute metrics and emit JSON/Markdown reports.
- [ ] 4.2 Create `src/cli.py` entry points (`prepare-data`, `train`, `evaluate`, `predict`) wiring the pipeline end-to-end.

## 5. Testing & Validation
- [ ] 5.1 Write unit tests for preprocessing, feature engineering, and model utilities (`tests/unit/`).
- [ ] 5.2 Add an integration test running the pipeline on a small sample dataset (`tests/integration/`).
- [ ] 5.3 Ensure `pytest --cov=src --cov-fail-under=85` passes locally; document command in README.

## 6. Finalization
- [ ] 6.1 Run lint/format (`black`, `isort`) and fix issues.
- [ ] 6.2 Collect final artifacts/metrics and attach to the PR as needed.
- [ ] 6.3 Update tasks checklist to reflect completion and request proposal approval.

