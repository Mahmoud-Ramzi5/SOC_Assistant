"""Train the leakage-safe 10-feature v2b XGBoost candidate."""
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
    from src.leakage_check_v2b import FEATURES, LABEL
except ModuleNotFoundError:
    from leakage_check_v2b import FEATURES, LABEL

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "v2b"
REPORTS_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_preprocessor() -> ColumnTransformer:
    numeric_steps = Pipeline(
        steps=[
            ("inf_to_nan", FunctionTransformer(np.nan_to_num, kw_args={"nan": np.nan, "posinf": np.nan, "neginf": np.nan}, feature_names_out="one-to-one")),
            ("impute_median", SimpleImputer(strategy="median")),
            ("clip_negative", FunctionTransformer(np.clip, kw_args={"a_min": 0, "a_max": None}, feature_names_out="one-to-one")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("flow_features", numeric_steps, FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> None:
    paths = {name: DATA_DIR / f"{name}.parquet" for name in ["train", "test", "test_cross"]}
    frames = {name: pd.read_parquet(path) for name, path in paths.items()}
    expected_columns = FEATURES + [LABEL]
    assertions = {
        "columns_exact_and_ordered": all(list(frame.columns) == expected_columns for frame in frames.values()),
        "train_rows_exact": len(frames["train"]) == 59589,
        "test_rows_exact": len(frames["test"]) == 14898,
        "test_cross_rows_exact": len(frames["test_cross"]) == 123727,
        "new_feature_nan_rate_below_10_percent": all(float(frames[name][FEATURES[7:]].isna().mean().max()) <= 0.10 for name in frames),
    }
    failed = [name for name, passed in assertions.items() if not passed]
    if failed:
        raise AssertionError(f"v2b pre-training assertions failed: {failed}")

    train = frames["train"]
    y_train = train[LABEL].astype(int)
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos
    classifier = xgboost.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=SEED,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
        tree_method="hist",
    )
    model = Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", classifier)])
    model.fit(train[FEATURES], y_train)
    model_path = MODEL_DIR / "soc_model_xgb_v2b.joblib"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    manifest = json.loads((DATA_DIR / "split_manifest.json").read_text())
    log = {
        "model": model_path.name,
        "dataset_scope": "CIC-IDS2017 v2b train.parquet only",
        "params": {
            "preprocessing": ["ColumnTransformer", "FunctionTransformer(nan_to_num)", "SimpleImputer(median)", "FunctionTransformer(clip a_min=0)", "FunctionTransformer(log1p)", "StandardScaler"],
            "remainder": "drop",
            "classifier": {"class": "XGBClassifier", "n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "random_state": SEED, "scale_pos_weight": scale_pos_weight, "eval_metric": "logloss", "use_label_encoder": False, "tree_method": "hist"},
            "features": FEATURES,
            "tuning": False,
        },
        "n_features": len(FEATURES),
        "feature_names": FEATURES,
        "aggregation_method": "median across 7-feature-identical source rows",
        "n_pos": n_pos,
        "n_neg": n_neg,
        "scale_pos_weight": scale_pos_weight,
        "class_weight": None,
        "row_counts": {
            "train": len(frames["train"]), "test": len(frames["test"]), "test_cross": len(frames["test_cross"]),
            "train_attack": int(frames["train"][LABEL].sum()), "test_attack": int(frames["test"][LABEL].sum()), "test_cross_attack": int(frames["test_cross"][LABEL].sum()),
            "train_attack_rate": float(frames["train"][LABEL].mean()), "test_attack_rate": float(frames["test"][LABEL].mean()), "test_cross_attack_rate": float(frames["test_cross"][LABEL].mean()),
        },
        "assertions": assertions,
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "model_sha256": sha256(model_path),
        "split_manifest_sha256": sha256(DATA_DIR / "split_manifest.json"),
        "manifest_aggregation_count": manifest["aggregation_count_7_tuples_with_multiple_source_matches"],
        "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__, "xgboost": xgboost.__version__},
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (REPORTS_DIR / "train_log_xgb_v2b.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
