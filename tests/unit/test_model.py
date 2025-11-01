import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import features, model


def _fit_sample_model(temp_config):
    texts = ["win cash", "claim prize", "see you soon", "are you free"]
    labels = ["spam", "spam", "ham", "ham"]
    vectorizer = features.build_vectorizer(temp_config)
    X = features.fit_vectorizer(vectorizer, texts)
    clf = model.train_model(temp_config, X, labels)
    return vectorizer, clf, X, labels


def test_train_model_returns_logistic_regression(temp_config):
    _, clf, _, _ = _fit_sample_model(temp_config)
    from sklearn.linear_model import LogisticRegression

    assert isinstance(clf, LogisticRegression)


def test_evaluate_model_returns_expected_metrics(temp_config):
    vectorizer, clf, X, labels = _fit_sample_model(temp_config)
    metrics = model.evaluate_model(clf, X, labels)
    for key in ("precision", "recall", "f1", "accuracy"):
        assert key in metrics
    assert metrics["confusion_matrix"]


def test_model_persistence_roundtrip(temp_config, tmp_path):
    vectorizer, clf, X, labels = _fit_sample_model(temp_config)
    model_path = tmp_path / "model.joblib"
    model.save_model(clf, model_path)
    reloaded = model.load_model(model_path)
    predictions = reloaded.predict(X)
    assert set(predictions) <= {"spam", "ham"}
