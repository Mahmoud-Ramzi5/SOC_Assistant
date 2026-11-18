"""Invariants for the committed baseline pipeline and prepared data."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from evalkit.metrics import _py, evaluate

ROOT = Path.cwd()
MODEL_PATH = ROOT / "models" / "soc_model_baseline.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test.parquet"
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]


def _load_artifacts():
    if not MODEL_PATH.exists() or not TEST_PATH.exists():
        pytest.skip("baseline model or processed test parquet is missing")
    return joblib.load(MODEL_PATH), pd.read_parquet(TEST_PATH)


def test_predict_proba_valid():
    pipe, test_df = _load_artifacts()
    proba = pipe.predict_proba(test_df[FEATURES])
    assert proba.shape == (len(test_df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)


def test_no_nan_in_transform():
    pipe, test_df = _load_artifacts()
    transformed = pipe.named_steps["preprocessor"].transform(test_df[FEATURES])
    assert np.isfinite(transformed).all()


def test_feature_order_stable():
    pipe, _ = _load_artifacts()
    assert list(pipe.feature_names_in_) == FEATURES


def test_no_train_test_row_overlap():
    if not MODEL_PATH.exists() or not TEST_PATH.exists() or not TRAIN_PATH.exists():
        pytest.skip("baseline model or processed train/test parquet is missing")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    merged = train_df[FEATURES + ["label"]].merge(
        test_df[FEATURES + ["label"]],
        on=FEATURES + ["label"],
        how="left",
        indicator=True,
    )
    assert set(merged["_merge"]) == {"left_only"}


def test_json_serializable():
    pipe, test_df = _load_artifacts()
    proba = pipe.predict_proba(test_df[FEATURES])[:, 1]
    report = evaluate(test_df["label"].to_numpy(), proba)
    json.dumps(_py(report))
