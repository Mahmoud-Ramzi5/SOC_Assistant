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
V1_FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
V4_FEATURES = ["src_packets", "dst_packets", "src_bytes", "dst_bytes"]
V5A_FEATURES = V4_FEATURES + ["src_mean_packet_bytes"]
V5B_FEATURES = V4_FEATURES + ["dst_mean_packet_bytes"]
EXPECTED_FEATURES_BY_MODEL = {
    "soc_model.joblib": ["legacy artifact — load skipped"],
    "soc_model_baseline.joblib": V1_FEATURES,
    "soc_model_balanced.joblib": V1_FEATURES,
    "soc_model_balanced_subsample.joblib": V1_FEATURES,
    "soc_model_lr.joblib": V1_FEATURES,
    "soc_model_hgb.joblib": V1_FEATURES,
    "soc_model_xgb.joblib": V1_FEATURES,
    "soc_model_xgb_v2b.joblib": V1_FEATURES
    + [
        "flow_bytes_per_second",
        "flow_packets_per_second",
        "packet_length_mean",
    ],
    "soc_model_xgb_v4.joblib": V4_FEATURES,
    "soc_model_xgb_v5a.joblib": V5A_FEATURES,
    "soc_model_xgb_v5b.joblib": V5B_FEATURES,
    "soc_model_xgb_v7.joblib": V1_FEATURES,
    "soc_model_xgb_v7_finetuned_warm.joblib": V1_FEATURES,
    "soc_model_xgb_v7_finetuned_fresh.joblib": V1_FEATURES,
    "soc_model_xgb_v7_finetuned_cse2018.joblib": V1_FEATURES,
    "soc_model_xgb_v7_p31.joblib": V1_FEATURES,
    "soc_model_xgb_v7_iat_p31.joblib": V1_FEATURES + ["flow_iat_mean", "flow_iat_std", "fwd_iat_mean", "bwd_iat_mean"],
    "soc_model_xgb_v7_flags_p31.joblib": V1_FEATURES + ["syn_flag_count", "fin_flag_count", "rst_flag_count", "psh_flag_count", "ack_flag_count", "urg_flag_count"],
    "soc_model_xgb_v7_iat_flags_p31.joblib": V1_FEATURES + ["flow_iat_mean", "flow_iat_std", "fwd_iat_mean", "bwd_iat_mean", "syn_flag_count", "fin_flag_count", "rst_flag_count", "psh_flag_count", "ack_flag_count", "urg_flag_count"],
    "soc_model_xgb_v7_no_port_p31.joblib": V1_FEATURES,
    "soc_model_mlp_source_only.joblib": V1_FEATURES,
    "soc_model_mlp_dann_unsup.joblib": V1_FEATURES,
    "soc_model_mlp_dann_sup.joblib": V1_FEATURES,
}
DATA_PATH_BY_MODEL = {
    "soc_model_xgb_v2b.joblib": ROOT / "data" / "processed" / "v2b" / "test.parquet",
    "soc_model_xgb_v4.joblib": ROOT / "data" / "processed" / "path_c" / "v4" / "test.parquet",
    "soc_model_xgb_v5a.joblib": ROOT / "data" / "processed" / "path_c" / "v5a" / "test.parquet",
    "soc_model_xgb_v5b.joblib": ROOT / "data" / "processed" / "path_c" / "v5b" / "test.parquet",
    "soc_model_xgb_v7.joblib": ROOT / "data" / "processed" / "path_c" / "v7" / "test.parquet",
    "soc_model_xgb_v7_finetuned_warm.joblib": TEST_PATH,
    "soc_model_xgb_v7_finetuned_fresh.joblib": TEST_PATH,
    "soc_model_xgb_v7_finetuned_cse2018.joblib": ROOT / "data" / "processed" / "v4_cse2018" / "test.parquet",
    "soc_model_xgb_v7_p31.joblib": ROOT / "data" / "processed" / "v4_p31" / "v7_test_p31.parquet",
    "soc_model_xgb_v7_iat_p31.joblib": ROOT / "data" / "processed" / "v4_p31" / "v7_iat_test_p31.parquet",
    "soc_model_xgb_v7_flags_p31.joblib": ROOT / "data" / "processed" / "v4_p31" / "v7_flags_test_p31.parquet",
    "soc_model_xgb_v7_iat_flags_p31.joblib": ROOT / "data" / "processed" / "v4_p31" / "v7_iat_flags_test_p31.parquet",
    "soc_model_xgb_v7_no_port_p31.joblib": ROOT / "data" / "processed" / "v4_p31" / "v7_no_port_test_p31.parquet",
}


@pytest.fixture(params=MODEL_PATHS, ids=lambda path: path.name)
def model_case(request):
    model_path = request.param
    expected_features = EXPECTED_FEATURES_BY_MODEL.get(model_path.name)
    if expected_features is None:
        pytest.skip("model not in schema map")
    data_path = DATA_PATH_BY_MODEL.get(model_path.name, TEST_PATH)
    return model_path, expected_features, data_path


def _load_artifacts(model_case):
    model_path, expected_features, data_path = model_case
    if not model_path.exists() or not data_path.exists():
        pytest.skip("model or processed test parquet is missing")
    pipe = joblib.load(model_path)
    if not hasattr(pipe, "predict_proba") or not hasattr(pipe, "named_steps"):
        pytest.skip(f"known non-Pipeline legacy artifact: {model_path.name}")
    return pipe, expected_features, pd.read_parquet(data_path)


def test_predict_proba_valid(model_case):
    pipe, expected_features, test_df = _load_artifacts(model_case)
    proba = pipe.predict_proba(test_df[expected_features])
    assert proba.shape == (len(test_df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)


def test_no_nan_in_transform(model_case):
    pipe, expected_features, test_df = _load_artifacts(model_case)
    transformed = pipe.named_steps["preprocessor"].transform(test_df[expected_features])
    assert np.isfinite(transformed).all()


def test_feature_order_stable(model_case):
    pipe, expected_features, _ = _load_artifacts(model_case)
    assert list(pipe.feature_names_in_) == expected_features


def test_no_train_test_row_overlap():
    if not TEST_PATH.exists() or not TRAIN_PATH.exists():
        pytest.skip("processed train/test parquet is missing")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    merged = train_df[V1_FEATURES + ["label"]].merge(
        test_df[V1_FEATURES + ["label"]],
        on=V1_FEATURES + ["label"],
        how="left",
        indicator=True,
    )
    assert set(merged["_merge"]) == {"left_only"}


def test_json_serializable(model_case):
    pipe, expected_features, test_df = _load_artifacts(model_case)
    proba = pipe.predict_proba(test_df[expected_features])[:, 1]
    report = evaluate(test_df["label"].to_numpy(), proba)
    json.dumps(_py(report))
