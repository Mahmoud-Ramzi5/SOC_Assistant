"""Train matched XGBoost models for the Path C feature ablation."""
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
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

try:
    from train import ROOT, SEED
except ModuleNotFoundError:
    from src.train import ROOT, SEED

PROCESSED_DIR = ROOT / "data" / "processed" / "path_c"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"
LABEL = "label"
VARIANTS = {
    "v4": ["src_packets", "dst_packets", "src_bytes", "dst_bytes"],
    "v5a": ["src_packets", "dst_packets", "src_bytes", "dst_bytes", "src_mean_packet_bytes"],
    "v5b": ["src_packets", "dst_packets", "src_bytes", "dst_bytes", "dst_mean_packet_bytes"],
    "v7": [
        "flow_duration_seconds",
        "src_packets",
        "dst_packets",
        "src_bytes",
        "dst_bytes",
        "src_mean_packet_bytes",
        "dst_mean_packet_bytes",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_preprocessor(features: list[str]) -> ColumnTransformer:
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
        transformers=[("flow_features", numeric_steps, features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def load_variant(variant: str, features: list[str]) -> tuple[dict[str, Path], dict[str, pd.DataFrame]]:
    paths = {
        split: PROCESSED_DIR / variant / f"{split}.parquet"
        for split in ("train", "test", "test_cross")
    }
    frames = {split: pd.read_parquet(path) for split, path in paths.items()}
    expected = features + [LABEL]
    for split, frame in frames.items():
        if list(frame.columns) != expected:
            raise AssertionError(f"{variant} {split} columns mismatch: {list(frame.columns)} != {expected}")
    return paths, frames


def train_one(variant: str, features: list[str]) -> dict[str, object]:
    paths, frames = load_variant(variant, features)
    train = frames["train"]
    y_train = train[LABEL].astype(int)
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            (
                "classifier",
                xgboost.XGBClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=SEED,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    use_label_encoder=False,
                    tree_method="hist",
                ),
            ),
        ]
    )
    model.fit(train[features], y_train)
    model_path = MODEL_DIR / f"soc_model_xgb_{variant}.joblib"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    row_counts = {split: int(len(frame)) for split, frame in frames.items()}
    log = {
        "variant": variant,
        "model": model_path.name,
        "features": features,
        "n_features": len(features),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "scale_pos_weight": scale_pos_weight,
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
            "classifier": {
                "class": "XGBClassifier",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 6,
                "random_state": SEED,
                "scale_pos_weight": scale_pos_weight,
                "eval_metric": "logloss",
                "tree_method": "hist",
            },
            "tuning": False,
        },
        "row_counts": row_counts,
        "sha256": {split: sha256(path) for split, path in paths.items()},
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
    return log


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {variant: train_one(variant, features) for variant, features in VARIANTS.items()}
    log = {
        "experiment": "Path C feature-invariant ablation",
        "variants": results,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (REPORTS_DIR / "train_log_path_c.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
