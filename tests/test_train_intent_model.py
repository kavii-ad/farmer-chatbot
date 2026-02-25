import os
import tempfile
import pandas as pd
import pytest

from train_intent_model import load_data, validate


def make_excel(df, path):
    df.to_excel(path, index=False)


def test_load_data_normal(tmp_path):
    df = pd.DataFrame({"question": ["Q1", "Q2"], "intent": ["i1", "i2"]})
    p = tmp_path / "data.xlsx"
    make_excel(df, p)

    loaded = load_data(str(p))
    assert list(loaded.columns) == ["question", "intent"]
    assert len(loaded) == 2


def test_load_data_header_in_first_row(tmp_path):
    # Simulate Excel where first row is header words and columns become Unnamed
    rows = [["question", "intent"], ["Which crop?", "crop_recommendation"]]
    df = pd.DataFrame(rows)
    p = tmp_path / "data_with_header_row.xlsx"
    make_excel(df, p)

    loaded = load_data(str(p))
    assert "question" in loaded.columns
    assert "intent" in loaded.columns
    assert loaded.shape[0] == 1


def test_load_data_missing_columns(tmp_path):
    df = pd.DataFrame({"foo": ["a"], "bar": ["b"]})
    p = tmp_path / "bad.xlsx"
    make_excel(df, p)

    with pytest.raises(KeyError) as excinfo:
        load_data(str(p))
    msg = str(excinfo.value)
    assert "Missing required column" in msg or "Missing required column(s)" in msg
    # ensure detected columns are listed for easier debugging
    assert "Detected columns" in msg or "foo" in msg


def test_validate_empty_questions():
    df = pd.DataFrame({"question": ["   ", None], "intent": ["i", "j"]})
    with pytest.raises(ValueError):
        validate(df)
