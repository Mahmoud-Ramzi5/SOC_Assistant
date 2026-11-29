"""Train the new CSE-2018 transfer and ranking-inversion artifacts."""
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

try:
    from prepare_data import FEATURES, LABEL, SEED
    from train import build_preprocessor
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, SEED
    from src.train import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
V4_DIR = ROOT / "data" / "processed" / "v4_cse2018"
CIC_TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
BASE_MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7.joblib"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "xgboost": xgboost.__version__,
    }


def make_xgb(n_estimators: int, learning_rate: float, scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=6,
        random_state=SEED,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
    )


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(V4_DIR / "train.parquet")
    test = pd.read_parquet(V4_DIR / "test.parquet")
    cic_train = pd.read_parquet(CIC_TRAIN_PATH)
    for name, frame in {"v4_train": train, "v4_test": test, "cic_train": cic_train}.items():
        expected = set(FEATURES + [LABEL])
        if not expected.issubset(frame.columns):
            raise AssertionError(f"{name} missing required columns: {expected - set(frame.columns)}")
    return train, test, cic_train


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    v4_train, v4_test, cic_train = load_frames()
    y_v4 = v4_train[LABEL].astype(int)
    n_pos = int(y_v4.sum())
    n_neg = int(len(y_v4) - n_pos)
    cse_scale_pos_weight = n_neg / n_pos

    # D.2: stratified 10% CSE-2018 warm-start sample.
    finetune_df, _ = train_test_split(v4_train, train_size=0.10, stratify=y_v4, random_state=SEED)
    finetune_df = finetune_df.reset_index(drop=True)
    y_ft = finetune_df[LABEL].astype(int)
    ft_scale_pos_weight = int((y_ft == 0).sum()) / int((y_ft == 1).sum())
    base = joblib.load(BASE_MODEL_PATH)
    preprocessor = base.named_steps["preprocessor"]
    base_classifier = base.named_steps["classifier"]
    original_booster = base_classifier.get_booster()
    if int(original_booster.num_boosted_rounds()) != 100:
        raise AssertionError("v7 base booster must contain exactly 100 rounds")
    warm_classifier = make_xgb(30, 0.01, ft_scale_pos_weight)
    transformed = preprocessor.transform(finetune_df[FEATURES])
    warm_classifier.fit(transformed, y_ft, xgb_model=original_booster)
    warm = Pipeline([("preprocessor", preprocessor), ("classifier", warm_classifier)])
    if id(warm.named_steps["preprocessor"]) != id(preprocessor):
        raise AssertionError("CSE warm-start preprocessor identity was not preserved")
    if int(warm.named_steps["classifier"].get_booster().num_boosted_rounds()) != 130:
        raise AssertionError("CSE warm-start did not add exactly 30 rounds")
    warm_path = MODEL_DIR / "soc_model_xgb_v7_finetuned_cse2018.joblib"
    joblib.dump(warm, warm_path)

    # D.3: fresh CSE-2018 in-domain XGBoost control.
    fresh_preprocessor = build_preprocessor()
    fresh_classifier = make_xgb(100, 0.1, cse_scale_pos_weight)
    fresh = Pipeline([("preprocessor", fresh_preprocessor), ("classifier", fresh_classifier)])
    fresh.fit(v4_train[FEATURES], y_v4)
    fresh_path = MODEL_DIR / "soc_model_xgb_cse2018_indomain.joblib"
    joblib.dump(fresh, fresh_path)

    # D.4: CIC-2017 ranking-inversion controls. XGBoost is the committed v7 model.
    y_cic = cic_train[LABEL].astype(int)
    cic_lr = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED, class_weight="balanced")),
    ])
    cic_rf = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=SEED, class_weight="balanced")),
    ])
    cic_lr.fit(cic_train[FEATURES], y_cic)
    cic_rf.fit(cic_train[FEATURES], y_cic)
    lr_path = MODEL_DIR / "soc_model_lr_cse2018_ranking.joblib"
    rf_path = MODEL_DIR / "soc_model_rf_cse2018_ranking.joblib"
    joblib.dump(cic_lr, lr_path)
    joblib.dump(cic_rf, rf_path)

    manifest_path = V4_DIR / "split_manifest.json"
    log = {
        "experiment": "v4 CSE-CIC-IDS2018 direct transfer",
        "source_paths": {"v4_train": str((V4_DIR / "train.parquet").relative_to(ROOT)), "v4_test": str((V4_DIR / "test.parquet").relative_to(ROOT)), "cic_train": str(CIC_TRAIN_PATH.relative_to(ROOT))},
        "source_sha256": {"v4_train": sha256(V4_DIR / "train.parquet"), "v4_test": sha256(V4_DIR / "test.parquet"), "cic_train": sha256(CIC_TRAIN_PATH), "split_manifest": sha256(manifest_path)},
        "row_counts": {"v4_train": int(len(v4_train)), "v4_test": int(len(v4_test)), "cic_train": int(len(cic_train)), "cse_finetune_sample": int(len(finetune_df))},
        "class_counts": {"v4_train_attack": n_pos, "v4_train_benign": n_neg, "cse_finetune_attack": int(y_ft.sum()), "cse_finetune_benign": int((y_ft == 0).sum())},
        "models": {
            "warm": {"path": str(warm_path.relative_to(ROOT)), "sha256": sha256(warm_path), "base_model": str(BASE_MODEL_PATH.relative_to(ROOT)), "base_model_sha256": sha256(BASE_MODEL_PATH), "additional_rounds": 30, "learning_rate": 0.01, "sample_fraction": 0.10, "preprocessor_reused_by_identity": True, "scale_pos_weight": ft_scale_pos_weight},
            "fresh_cse2018": {"path": str(fresh_path.relative_to(ROOT)), "sha256": sha256(fresh_path), "n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "scale_pos_weight": cse_scale_pos_weight},
            "lr_cic_ranking": {"path": str(lr_path.relative_to(ROOT)), "sha256": sha256(lr_path), "solver": "lbfgs", "max_iter": 1000, "class_weight": "balanced"},
            "rf_cic_ranking": {"path": str(rf_path.relative_to(ROOT)), "sha256": sha256(rf_path), "n_estimators": 100, "max_features": "sqrt", "class_weight": "balanced"},
        },
        "evaluation_model_reuse": {"v7_zero_shot": str(BASE_MODEL_PATH.relative_to(ROOT)), "v7_zero_shot_sha256": sha256(BASE_MODEL_PATH)},
        "library_versions": versions(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    log_path = REPORTS_DIR / "train_log_v4_cse2018.json"
    log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
