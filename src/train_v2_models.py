"""Train controlled v2 classifier-class variants on the committed feature pipeline."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    from src.train import FEATURES, EXPECTED_COLUMNS, ROOT, SEED, build_preprocessor, sha256
except ModuleNotFoundError:
    from train import FEATURES, EXPECTED_COLUMNS, ROOT, SEED, build_preprocessor, sha256

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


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


def _classifier_specs(scale_pos_weight):
    return {
        "lr": {
            "model_name": "soc_model_lr.joblib",
            "log_name": "train_log_lr.json",
            "classifier": LogisticRegression(
                solver="lbfgs",
                max_iter=1000,
                random_state=SEED,
                class_weight="balanced",
            ),
            "classifier_params": {
                "class": "LogisticRegression",
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": SEED,
                "class_weight": "balanced",
            },
            "class_weight": "balanced",
        },
        "hgb": {
            "model_name": "soc_model_hgb.joblib",
            "log_name": "train_log_hgb.json",
            "classifier": HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.1,
                random_state=SEED,
                class_weight="balanced",
            ),
            "classifier_params": {
                "class": "HistGradientBoostingClassifier",
                "max_iter": 100,
                "learning_rate": 0.1,
                "random_state": SEED,
                "class_weight": "balanced",
            },
            "class_weight": "balanced",
        },
        "xgb": {
            "model_name": "soc_model_xgb.joblib",
            "log_name": "train_log_xgb.json",
            "classifier": xgboost.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=SEED,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                use_label_encoder=False,
                tree_method="hist",
            ),
            "classifier_params": {
                "class": "XGBClassifier",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 6,
                "random_state": SEED,
                "scale_pos_weight": scale_pos_weight,
                "eval_metric": "logloss",
                "use_label_encoder": False,
                "tree_method": "hist",
            },
            "class_weight": None,
        },
    }


def _train_one(name, spec, paths, frames, assertions, n_pos, n_neg, scale_pos_weight):
    train = frames["train"]
    y_train = train["label"].astype(int)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", spec["classifier"]),
        ]
    )
    pipe.fit(train[FEATURES], y_train)
    model_path = MODEL_DIR / spec["model_name"]
    joblib.dump(pipe, model_path)
    log = {
        "model": spec["model_name"],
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
            "classifier": spec["classifier_params"],
            "features": FEATURES,
            "tuning": False,
        },
        "n_pos": n_pos,
        "n_neg": n_neg,
        "scale_pos_weight": scale_pos_weight,
        "class_weight": spec["class_weight"],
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
        "assertions": assertions,
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "model_sha256": sha256(model_path),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "xgboost": xgboost.__version__,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (REPORTS_DIR / spec["log_name"]).write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths, frames, assertions = _load_and_assert_frames()
    y_train = frames["train"]["label"].astype(int)
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos
    results = {}
    for name, spec in _classifier_specs(scale_pos_weight).items():
        results[name] = _train_one(name, spec, paths, frames, assertions, n_pos, n_neg, scale_pos_weight)
        print(json.dumps(results[name], indent=2))


if __name__ == "__main__":
    main()
