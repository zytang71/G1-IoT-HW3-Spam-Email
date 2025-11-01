import pandas as pd

from src import data_pipeline


def test_preprocess_dataframe_normalizes_text():
    df = pd.DataFrame({"label": ["Spam"], "message": [" HELLO\nWORLD "]})
    processed = data_pipeline.preprocess_dataframe(df)
    assert processed.loc[0, "label"] == "spam"
    assert processed.loc[0, "message"] == "hello world"


def test_split_dataset_preserves_balance(temp_config):
    df = pd.DataFrame(
        {
            "label": ["spam", "spam", "ham", "ham"],
            "message": ["a", "b", "c", "d"],
        }
    )
    train_df, val_df = data_pipeline.split_dataset(
        df,
        test_size=temp_config.test_size,
        random_state=temp_config.random_state,
        stratify=temp_config.stratify,
    )
    assert set(train_df["label"]) == set(val_df["label"]) == {"spam", "ham"}


def test_prepare_data_creates_processed_files(temp_config):
    prepared = data_pipeline.prepare_data(temp_config)
    assert prepared.train_path.exists()
    assert prepared.validation_path.exists()
