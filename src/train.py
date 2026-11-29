"""Train the reproducible CIC-only baseline model."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
EXPECTED_COLUMNS = FEATURES + ["label"]
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


def sha256(path: Path) -> str:
    """Return a file SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_preprocessor() -> ColumnTransformer:
    """Build the notebook's exact seven-feature preprocessing transformer."""
    numeric_steps = Pipeline(
        steps=[
            (
                "inf_to_nan",
                FunctionTransformer(
                    np.nan_to_num,
                    kw_args={"nan": np.nan, "posinf": np.nan, "neginf": np.nan},
                    feature_names_out="one-to-one",
                ),
            ),
            ("impute_median", SimpleImputer(strategy="median")),
            (
                "clip_negative",
                FunctionTransformer(
                    np.clip,
                    kw_args={"a_min": 0, "a_max": None},
                    feature_names_out="one-to-one",
                ),
            ),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("flow_features", numeric_steps, FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model() -> Pipeline:
    """Build the unfitted baseline pipeline without tuning or added features."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_features="sqrt",
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    """Assert inputs, fit on train.parquet only, and write model/training provenance."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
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

    train = frames["train"]
    model = build_model()
    model.fit(train[FEATURES], train["label"].astype(int))
    model_path = MODEL_DIR / "soc_model_baseline.joblib"
    joblib.dump(model, model_path)

    log = {
        "model": "soc_model_baseline.joblib",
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
    (REPORTS_DIR / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
