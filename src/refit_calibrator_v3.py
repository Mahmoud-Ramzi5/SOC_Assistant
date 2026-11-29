"""Refit probability calibrators on warm v3 classifier-only OOF scores."""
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
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

try:
    from prepare_data import FEATURES, LABEL
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
WARM_MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7_finetuned_warm.joblib"
ISOTONIC_PATH = ROOT / "models" / "calibrator_isotonic_v3.joblib"
PLATT_PATH = ROOT / "models" / "calibrator_platt_v3.joblib"
LOG_PATH = ROOT / "reports" / "train_log_calibrator_v3.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()


def main() -> None:
    train_df = pd.read_parquet(TRAIN_PATH)
    warm_pipeline = joblib.load(WARM_MODEL_PATH)
    X = train_df[FEATURES]
    y = train_df[LABEL].astype(int).to_numpy()
    preprocessor = warm_pipeline.named_steps["preprocessor"]
    classifier = warm_pipeline.named_steps["classifier"]
    X_transformed = preprocessor.transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    classifier_for_cv = clone(classifier)
    oof = cross_val_predict(
        classifier_for_cv,
        X_transformed,
        y,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    if not np.isfinite(oof).all():
        raise AssertionError("OOF scores contain non-finite values")

    isotonic = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    platt = LogisticRegression(C=1e10).fit(oof.reshape(-1, 1), y)
    joblib.dump(isotonic, ISOTONIC_PATH)
    joblib.dump(platt, PLATT_PATH)

    log = {
        "experiment": "v3 warm-model calibrator refit",
        "warm_model": WARM_MODEL_PATH.name,
        "warm_model_sha256": sha256(WARM_MODEL_PATH),
        "train_path": str(TRAIN_PATH.relative_to(ROOT)),
        "train_sha256": sha256(TRAIN_PATH),
        "row_counts": {
            "train": int(len(train_df)),
            "positive": int(y.sum()),
            "negative": int(len(y) - y.sum()),
            "oof": int(len(oof)),
        },
        "cross_validation": {
            "method": "classifier-only cross_val_predict on frozen warm preprocessor transform",
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
            "preprocessor_frozen": True,
        },
        "oof_sha256": bytes_sha256(oof),
        "calibrators": {
            "isotonic": {
                "path": ISOTONIC_PATH.name,
                "sha256": sha256(ISOTONIC_PATH),
                "out_of_bounds": "clip",
            },
            "platt": {
                "path": PLATT_PATH.name,
                "sha256": sha256(PLATT_PATH),
                "C": 1e10,
            },
        },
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
    LOG_PATH.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
