"""Train warm-start and fresh-on-UNSW v3 fine-tuned XGBoost models."""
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
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

try:
    from prepare_data import FEATURES, LABEL
    from train import build_preprocessor
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL
    from src.train import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SAMPLE_PATH = ROOT / "data" / "processed" / "v3_finetune" / "train.parquet"
MANIFEST_PATH = ROOT / "data" / "processed" / "v3_finetune" / "sampling_manifest.json"
BASE_MODEL_PATH = MODEL_DIR / "soc_model_xgb_v7.joblib"
WARM_MODEL_PATH = MODEL_DIR / "soc_model_xgb_v7_finetuned_warm.joblib"
FRESH_MODEL_PATH = MODEL_DIR / "soc_model_xgb_v7_finetuned_fresh.joblib"
LOG_PATH = REPORTS_DIR / "train_log_v3_finetune.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "xgboost": xgboost.__version__,
    }


def make_classifier(*, n_estimators: int, learning_rate: float, scale_pos_weight: float, **kwargs: object) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=6,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        **kwargs,
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    finetune_df = pd.read_parquet(SAMPLE_PATH)
    if list(finetune_df.columns) != FEATURES + [LABEL, "raw_label"]:
        raise AssertionError(f"fine-tune columns mismatch: {list(finetune_df.columns)}")
    y = finetune_df[LABEL].astype(int)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        raise AssertionError(f"invalid fine-tune class counts: n_pos={n_pos}, n_neg={n_neg}")
    scale_pos_weight = n_neg / n_pos

    v7_pipeline = joblib.load(BASE_MODEL_PATH)
    preprocessor = v7_pipeline.named_steps["preprocessor"]
    cic_booster = v7_pipeline.named_steps["classifier"].get_booster()
    original_n_rounds = int(cic_booster.num_boosted_rounds())
    if original_n_rounds != 100:
        raise AssertionError(f"unexpected original_n_rounds={original_n_rounds}; expected 100")

    warm_classifier = make_classifier(
        n_estimators=30,
        learning_rate=0.01,
        scale_pos_weight=scale_pos_weight,
    )
    assert not hasattr(warm_classifier, "xgb_model") or warm_classifier.xgb_model is None, (
        "xgb_model must not be set on the constructor in XGBoost 3.x; "
        "pass it to fit() instead"
    )
    transformed = preprocessor.transform(finetune_df[FEATURES])
    warm_classifier.fit(transformed, y, xgb_model=cic_booster)
    warm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", warm_classifier),
    ])
    preprocessor_identity_verified = id(warm_pipeline.named_steps["preprocessor"]) == id(preprocessor)
    if not preprocessor_identity_verified:
        raise AssertionError("warm-start preprocessor identity was not preserved")
    warm_booster = warm_pipeline.named_steps["classifier"].get_booster()
    warm_n_rounds = int(warm_booster.num_boosted_rounds())
    if warm_n_rounds != original_n_rounds + 30:
        raise AssertionError(
            f"warm-start failed: original_n_rounds={original_n_rounds}, warm_n_rounds={warm_n_rounds}, "
            f"xgboost={xgboost.__version__}"
        )
    joblib.dump(warm_pipeline, WARM_MODEL_PATH)

    fresh_preprocessor = build_preprocessor()
    fresh_classifier = make_classifier(
        n_estimators=100,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
    )
    fresh_pipeline = Pipeline([
        ("preprocessor", fresh_preprocessor),
        ("classifier", fresh_classifier),
    ])
    fresh_pipeline.fit(finetune_df[FEATURES], y)
    joblib.dump(fresh_pipeline, FRESH_MODEL_PATH)

    log = {
        "experiment": "v3 UNSW fine-tuning",
        "base_model": BASE_MODEL_PATH.name,
        "sample_path": str(SAMPLE_PATH.relative_to(ROOT)),
        "sampling_manifest": manifest,
        "sample_counts": {
            "total": int(len(finetune_df)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_attack_sample": int(manifest["n_attack_sample"]),
            "n_normal_sample": int(manifest["n_normal_sample"]),
        },
        "original_n_rounds": original_n_rounds,
        "warm_n_rounds": warm_n_rounds,
        "scale_pos_weight": scale_pos_weight,
        "warm_start": {
            "model": WARM_MODEL_PATH.name,
            "n_estimators_additional": 30,
            "learning_rate": 0.01,
            "max_depth": 6,
            "random_state": 42,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "preprocessor_reused": True,
            "preprocessor_identity_verified": preprocessor_identity_verified,
        },
        "fresh_on_unsw": {
            "model": FRESH_MODEL_PATH.name,
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 6,
            "random_state": 42,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "preprocessor_reused": False,
            "preprocessor_fit_on": "UNSW fine-tune sample",
        },
        "model_sha256": {
            "warm": sha256(WARM_MODEL_PATH),
            "fresh": sha256(FRESH_MODEL_PATH),
        },
        "library_versions": library_versions(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    LOG_PATH.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
