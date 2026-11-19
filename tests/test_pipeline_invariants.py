"""Invariants for the committed baseline and class-weighted pipeline models."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from evalkit.metrics import _py, evaluate

ROOT = Path.cwd()
TEST_PATH = ROOT / "data" / "processed" / "test.parquet"
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
MODEL_PATHS = sorted(ROOT.glob("models/*.joblib"))
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]


@pytest.fixture(params=MODEL_PATHS, ids=lambda path: path.name)
def model_path(request):
    return request.param


def _load_artifacts(model_path):
    if not model_path.exists() or not TEST_PATH.exists():
        pytest.skip("model or processed test parquet is missing")
    pipe = joblib.load(model_path)
    if not hasattr(pipe, "predict_proba") or not hasattr(pipe, "named_steps"):
        pytest.skip(f"known non-Pipeline legacy artifact: {model_path.name}")
    return pipe, pd.read_parquet(TEST_PATH)


def test_predict_proba_valid(model_path):
    pipe, test_df = _load_artifacts(model_path)
    proba = pipe.predict_proba(test_df[FEATURES])
    assert proba.shape == (len(test_df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)


def test_no_nan_in_transform(model_path):
    pipe, test_df = _load_artifacts(model_path)
    transformed = pipe.named_steps["preprocessor"].transform(test_df[FEATURES])
    assert np.isfinite(transformed).all()


def test_feature_order_stable(model_path):
    pipe, _ = _load_artifacts(model_path)
    assert list(pipe.feature_names_in_) == FEATURES


def test_no_train_test_row_overlap():
    if not TEST_PATH.exists() or not TRAIN_PATH.exists():
        pytest.skip("processed train/test parquet is missing")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    merged = train_df[FEATURES + ["label"]].merge(
        test_df[FEATURES + ["label"]],
        on=FEATURES + ["label"],
        how="left",
        indicator=True,
    )
    assert set(merged["_merge"]) == {"left_only"}


def test_json_serializable(model_path):
    pipe, test_df = _load_artifacts(model_path)
    proba = pipe.predict_proba(test_df[FEATURES])[:, 1]
    report = evaluate(test_df["label"].to_numpy(), proba)
    json.dumps(_py(report))
