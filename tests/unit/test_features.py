from pathlib import Path

from src import features


def test_build_vectorizer_uses_config(temp_config):
    vectorizer = features.build_vectorizer(temp_config)
    assert vectorizer.stop_words == "english"
    assert vectorizer.sublinear_tf is True


def test_vectorizer_persistence_roundtrip(tmp_path, temp_config):
    vectorizer = features.build_vectorizer(temp_config)
    matrix = features.fit_vectorizer(vectorizer, ["win cash now", "let's grab lunch"])
    assert matrix.shape[0] == 2

    destination = tmp_path / "vectorizer.joblib"
    features.save_vectorizer(vectorizer, destination)
    loaded = features.load_vectorizer(destination)
    transformed = features.transform_texts(loaded, ["win more cash"])
    assert transformed.shape[0] == 1
