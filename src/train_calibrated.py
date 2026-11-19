"""Fit analyst-facing probability calibrators on out-of-fold training predictions."""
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "soc_model_balanced_subsample.joblib"
TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"
ISOTONIC_PATH = ROOT / "models" / "calibrator_isotonic.joblib"
PLATT_PATH = ROOT / "models" / "calibrator_platt.joblib"
OOF_PATH = ROOT / "reports" / "calibration_oof.npy"
LOG_PATH = ROOT / "reports" / "train_log_calibrated.json"
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
WARNING = (
    "Base model is trained on the full train.parquet; calibrator is fit on cross_val_predict OOF scores, "
    "which come from 5 models each trained on 80% of train.parquet. This is the standard calibration "
    "methodology; note it in the summary."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    train_df = pd.read_parquet(TRAIN_PATH)
    pipe = joblib.load(MODEL_PATH)
    X_train = train_df[FEATURES]
    y_train = train_df["label"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(
        pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    np.save(OOF_PATH, oof_proba)

    isotonic = IsotonicRegression(out_of_bounds="clip").fit(oof_proba, y_train)
    platt = LogisticRegression(C=1e10).fit(oof_proba.reshape(-1, 1), y_train)
    joblib.dump(isotonic, ISOTONIC_PATH)
    joblib.dump(platt, PLATT_PATH)

    log = {
        "base_model": str(MODEL_PATH.name),
        "base_model_sha256": sha256(MODEL_PATH),
        "calibration_set_size": int(len(y_train)),
        "oof_prediction_sha256": sha256(OOF_PATH),
        "calibrator_hashes": {
            "isotonic": sha256(ISOTONIC_PATH),
            "platt": sha256(PLATT_PATH),
        },
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "warning": WARNING,
    }
    LOG_PATH.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
