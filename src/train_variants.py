"""Train controlled class-weight variants of the committed baseline pipeline."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

try:
    from src.train import FEATURES, EXPECTED_COLUMNS, ROOT, SEED, build_preprocessor, sha256
except ModuleNotFoundError:
    from train import FEATURES, EXPECTED_COLUMNS, ROOT, SEED, build_preprocessor, sha256

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


def train_variant(class_weight):
    """Build a baseline-identical pipeline with only class_weight changed."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_features="sqrt",
                    random_state=SEED,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def _load_and_assert_frames():
    paths = {
        "train": PROCESSED_DIR / "train.parquet",
        "test": PROCESSED_DIR / "test.parquet",
        "test_cross": PROCESSED_DIR / "test_cross.parquet",
    }
    frames = {name: pd.read_parquet(path) for name, path in paths.items()}
    assertions = {
        "train_columns_exact_and_ordered": list(frames["train"].columns) == EXPECTED_COLUMNS,
        "train_rows_exact": len(frames["train"]) == 59_589,
        "train_attack_rate_rounds_to_16_58_percent": round(float(frames["train"]["label"].mean()) * 100, 2) == 16.58,
        "test_cross_rows_exact": len(frames["test_cross"]) == 123_727,
        "test_cross_attack_rate_rounds_to_45_03_percent": round(float(frames["test_cross"]["label"].mean()) * 100, 2) == 45.03,
        "test_imbalance_within_15_to_18_percent": 0.15 <= float(frames["test"]["label"].mean()) <= 0.18,
    }
    failed = [name for name, passed in assertions.items() if not passed]
    if failed:
        raise AssertionError(f"pre-training assertions failed: {failed}")
    return paths, frames, assertions


def _train_one(class_weight, model_name, log_name, paths, frames, assertions):
    train = frames["train"]
    y_train = train["label"].astype(int)
    model = train_variant(class_weight)
    model.fit(train[FEATURES], y_train)
    model_path = MODEL_DIR / model_name
    joblib.dump(model, model_path)

    n_train = len(y_train)
    n_pos = int(y_train.sum())
    n_neg = n_train - n_pos
    log = {
        "model": model_name,
        "dataset_scope": "CIC-IDS2017 train.parquet only",
        "params": {
            "preprocessing": [
                "ColumnTransformer",
                "FunctionTransformer(nan_to_num)",
                "SimpleImputer(median)",
                "FunctionTransformer(clip a_min=0)",
                "FunctionTransformer(log1p)",
                "StandardScaler",
            ],
            "remainder": "drop",
            "classifier": "RandomForestClassifier",
            "n_estimators": 100,
            "max_features": "sqrt",
            "random_state": SEED,
            "class_weight": class_weight,
            "features": FEATURES,
            "tuning": False,
        },
        "row_counts": {
            "train": int(len(frames["train"])),
            "test": int(len(frames["test"])),
            "test_cross": int(len(frames["test_cross"])),
            "train_attack": int(frames["train"]["label"].sum()),
            "test_attack": int(frames["test"]["label"].sum()),
            "test_cross_attack": int(frames["test_cross"]["label"].sum()),
            "train_attack_rate": float(frames["train"]["label"].mean()),
            "test_attack_rate": float(frames["test"]["label"].mean()),
            "test_cross_attack_rate": float(frames["test_cross"]["label"].mean()),
        },
        "effective_class_weights": {
            "pos_weight": n_train / (2 * n_pos),
            "neg_weight": n_train / (2 * n_neg),
        },
        "assertions": assertions,
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "model_sha256": sha256(model_path),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (REPORTS_DIR / log_name).write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths, frames, assertions = _load_and_assert_frames()
    for class_weight, model_name, log_name in [
        ("balanced", "soc_model_balanced.joblib", "train_log_balanced.json"),
        ("balanced_subsample", "soc_model_balanced_subsample.joblib", "train_log_balanced_subsample.json"),
    ]:
        print(json.dumps(_train_one(class_weight, model_name, log_name, paths, frames, assertions), indent=2))


if __name__ == "__main__":
    main()
