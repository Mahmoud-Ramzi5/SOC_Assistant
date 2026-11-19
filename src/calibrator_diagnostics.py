"""Diagnose calibrator mappings and operating-point preservation."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "soc_model_balanced_subsample.joblib"
DATA_PATH = ROOT / "data" / "processed" / "test.parquet"
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]


def apply_calibrator(calibrator, raw):
    values = np.asarray(raw, dtype=float)
    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(values.reshape(-1, 1))[:, 1]
    return np.asarray(calibrator.predict(values), dtype=float)


def main() -> None:
    pipe = joblib.load(MODEL_PATH)
    frame = pd.read_parquet(DATA_PATH)
    y = frame["label"].astype(int).to_numpy()
    raw = pipe.predict_proba(frame[FEATURES])[:, 1]
    raw_unique = sorted(float(x) for x in np.unique(raw))
    raw_high = sorted(float(x) for x in np.unique(raw[(raw >= 0.95) & (raw <= 1.0)]))
    uncalibrated = json.loads((ROOT / "reports" / "baseline_balanced_subsample.json").read_text())
    methods = {}
    for method in ["isotonic", "platt"]:
        calibrator = joblib.load(ROOT / "models" / f"calibrator_{method}.joblib")
        mapped = apply_calibrator(calibrator, raw_high)
        calibrated_report = json.loads((ROOT / "reports" / f"calibrated_{method}.json").read_text())
        calibrated_threshold = calibrated_report["threshold_sweep"]["f1_optimal"]["threshold"]
        calibrated_proba = apply_calibrator(calibrator, raw)
        calibrated_cm = confusion_matrix(y, calibrated_proba >= calibrated_threshold, labels=[0, 1]).ravel()
        raw_candidates = [value for value in raw_unique if apply_calibrator(calibrator, [value])[0] >= calibrated_threshold]
        raw_equivalent = min(raw_candidates) if raw_candidates else None
        raw_cm = None
        if raw_equivalent is not None:
            raw_cm = confusion_matrix(y, raw >= raw_equivalent, labels=[0, 1]).ravel().tolist()
        methods[method] = {
            "mapping": {str(raw_value): float(mapped[index]) for index, raw_value in enumerate(raw_high)},
            "calibrated_f1_optimal_threshold": float(calibrated_threshold),
            "calibrated_f1_optimal_confusion_matrix": {
                "tn": int(calibrated_cm[0]),
                "fp": int(calibrated_cm[1]),
                "fn": int(calibrated_cm[2]),
                "tp": int(calibrated_cm[3]),
            },
            "raw_equivalent_smallest_raw_probability": raw_equivalent,
            "raw_equivalent_confusion_matrix": None if raw_cm is None else {
                "tn": int(raw_cm[0]),
                "fp": int(raw_cm[1]),
                "fn": int(raw_cm[2]),
                "tp": int(raw_cm[3]),
            },
        }
    report = {
        "raw_probability_values_0.95_to_1.0": raw_high,
        "uncalibrated_confusion_matrix": uncalibrated["confusion_matrix"],
        "isotonic": methods["isotonic"],
        "platt": methods["platt"],
    }
    output = ROOT / "reports" / "calibrator_response.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
