"""Train the five Path 3.1 CIC-2017 feature variants."""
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
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "v4_p31"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
BASE = ["flow_duration_seconds", "src_packets", "dst_packets", "src_bytes", "dst_bytes", "src_mean_packet_bytes", "dst_mean_packet_bytes"]
IAT = ["flow_iat_mean", "flow_iat_std", "fwd_iat_mean", "bwd_iat_mean"]
FLAGS = ["syn_flag_count", "fin_flag_count", "rst_flag_count", "psh_flag_count", "ack_flag_count", "urg_flag_count"]
VARIANTS = {"v7": BASE, "v7_iat": BASE + IAT, "v7_flags": BASE + FLAGS, "v7_iat_flags": BASE + IAT + FLAGS, "v7_no_port": BASE}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = Pipeline([
        ("inf_to_nan", FunctionTransformer(np.nan_to_num, kw_args={"nan": np.nan, "posinf": np.nan, "neginf": np.nan}, feature_names_out="one-to-one")),
        ("impute_median", SimpleImputer(strategy="median")),
        ("clip_negative", FunctionTransformer(np.clip, kw_args={"a_min": 0, "a_max": None}, feature_names_out="one-to-one")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("flow_features", numeric, features)], remainder="drop", verbose_feature_names_out=False)


def model(features: list[str]) -> Pipeline:
    return Pipeline([
        ("preprocessor", preprocessor(features)),
        ("classifier", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, scale_pos_weight=1.0, random_state=42, eval_metric="logloss", tree_method="hist")),
    ])


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    logs = {"experiment": "v4 Path 3.1 behavioral feature expansion", "variants": {}, "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__, "xgboost": xgboost.__version__}, "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
    for variant, features in VARIANTS.items():
        train_path = DATA / f"{variant}_train_p31.parquet"
        train = pd.read_parquet(train_path)
        if list(train[features].columns) != features:
            raise AssertionError(f"{variant}: feature order mismatch")
        pipe = model(features)
        pipe.fit(train[features], train["label"].astype(int))
        out = MODELS / f"soc_model_xgb_{variant}_p31.joblib"
        joblib.dump(pipe, out)
        logs["variants"][variant] = {"features": features, "n_features": len(features), "train_rows": len(train), "attack_rows": int(train["label"].sum()), "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "scale_pos_weight": 1.0, "random_state": 42, "tree_method": "hist"}, "model_path": str(out.relative_to(ROOT)), "model_sha256": sha256(out)}
    path = REPORTS / "train_log_v4_path3_p31.json"
    path.write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(logs, indent=2))


if __name__ == "__main__":
    main()
