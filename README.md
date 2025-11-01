# SMS Spam Classifier

An end-to-end pipeline for detecting SMS spam (ham vs spam) using logistic regression. The project ingests the widely-used `sms_spam_no_header.csv` dataset, performs reproducible preprocessing, trains a TF-IDF + logistic regression model, evaluates it with rich metrics, and ships an interactive Streamlit dashboard for showcasing results.

---

## 🚀 Highlights

- **Deterministic data pipeline** – downloads, cleans, and stratifies the SMS dataset with reproducible seeds.
- **Config-driven modeling** – TF-IDF vectorizer and logistic regression hyperparameters live in `config/default.yaml`.
- **Automated testing** – pytest suite (unit + integration) with 85% coverage gate enforced in CI.
- **Interactive analytics** – Streamlit dashboard visualises class balance, token importance, model metrics, ROC & PR curves, and sample predictions.
- **Artefact preservation** – every training run saves vectorizer, model, config snapshot, metrics, and Markdown report under `artifacts/<timestamp>/`.

---

## 🧰 Tech Stack

- Python 3.11
- pandas, numpy, scikit-learn
- TfidfVectorizer + LogisticRegression
- Streamlit, Altair for dashboards
- pytest, pytest-cov for testing
- black, isort for formatting

---

## 📁 Project Structure

```
.
├── config/            # YAML configuration (paths, vectoriser & model params, reporting options)
├── data/
│   ├── raw/           # Cached source dataset (downloaded once)
│   └── processed/     # Train/validation splits produced by preprocessing
├── artifacts/         # Timestamped model artefacts, metrics, and reports
├── src/               # Pipeline modules (config, data_pipeline, features, model, evaluate, CLI)
├── tests/             # Pytest suites (unit + integration)
├── streamlit_app.py   # Streamlit demo
├── environment.yml    # Conda environment definition
└── openspec/          # Spec-driven change management (proposal, tasks, etc.)
```

---

## ✅ Prerequisites

- Conda installed locally
- Existing `IoT` conda environment (or create from `environment.yml`)

```bash
conda env create -f environment.yml   # first-time setup
conda activate IoT
pip install -e .                      # optional: editable install for src/
```

---

## 🛠️ Workflow

```bash
# 1. Activate environment
conda activate IoT

# 2. Prepare dataset (downloads & preprocesses into data/processed/)
python -m src.cli prepare-data

# 3. Train model (stores artefacts under artifacts/<timestamp>/)
python -m src.cli train

# 4. Evaluate latest artefact (refresh metrics & Markdown report)
python -m src.cli evaluate

# 5. Launch Streamlit dashboard locally (for development)
streamlit run streamlit_app.py
```

### Production Dashboard

A GitHub-backed Streamlit deployment is available at: **(add your Streamlit app URL here)**.  
The hosted app automatically pulls the latest artefacts from `artifacts/` when the repository is updated.

### Streamlit Dashboard

- **Class Distribution** – dataset balance across ham vs spam.
- **Model Performance** – metric cards, bar chart, and tabular summary (accuracy, precision, recall, F1, ROC-AUC).
- **ROC & Precision-Recall curves** – computed on the validation split with AUC annotations.
- **Top Tokens by Class** – TF-IDF feature weights that influence ham/spam predictions most.
- **Sample Predictions** – canned SMS messages scored by the trained model.

---

## 🧪 Testing & Quality

```bash
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=85
black .
isort .
```

---

## 📦 Artefacts

Each training run creates a new directory under `artifacts/<YYYYMMDD_HHMMSS>/` containing:

- `vectorizer.joblib` – fitted TF-IDF vectorizer
- `model.joblib` – trained logistic regression model
- `metrics.json` – structured metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report)
- `report.md` – Markdown summary for quick sharing
- `config.json` – snapshot of the configuration used for the run

Point the CLI or dashboard to a specific artefact directory when you want to inspect historical runs.

---

## 📊 Dataset

- Source: [`sms_spam_no_header.csv`](https://raw.githubusercontent.com/PacktPublishing/Hands-On-Artificial-Intelligence-for-Cybersecurity/refs/heads/master/Chapter03/datasets/sms_spam_no_header.csv)
- Format: two columns (`label`, `message`), no header row
- Notes: dataset is cached locally on first download; rerun `prepare-data --force` to refresh.

---

## 🤝 Contributing

1. Fork & clone the repo.
2. Create a feature branch (`feature/short-description`).
3. Ensure tests and linters pass (`pytest`, `black`, `isort`).
4. Open a PR with context, screenshots (Streamlit), and reference to relevant specs/tasks in `openspec/`.

---

## ⚖️ License

Specify your project licence here (e.g., MIT, Apache 2.0). Replace this line once the licence is decided.
