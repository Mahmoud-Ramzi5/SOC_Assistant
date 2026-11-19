"""Quantify probability granularity and F1 threshold brittleness."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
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
MODEL_PATHS = {
    "baseline": ROOT / "models" / "soc_model_baseline.joblib",
    "balanced_subsample": ROOT / "models" / "soc_model_balanced_subsample.joblib",
    "lr": ROOT / "models" / "soc_model_lr.joblib",
    "hgb": ROOT / "models" / "soc_model_hgb.joblib",
    "xgb": ROOT / "models" / "soc_model_xgb.joblib",
}


def evaluate_thresholds(y, proba):
    thresholds = np.unique(proba)
    scores = np.asarray([
        f1_score(y, proba >= threshold, zero_division=0) for threshold in thresholds
    ])
    optimal_index = int(np.argmax(scores))
    optimal_threshold = float(thresholds[optimal_index])
    optimal_f1 = float(scores[optimal_index])

    lower = optimal_threshold - 0.1
    near_mask = (thresholds >= lower) & (thresholds <= optimal_threshold)
    near_scores = scores[near_mask]
    f1_range = float(near_scores.max() - near_scores.min()) if near_scores.size else 0.0

    flat_mask = scores >= (optimal_f1 - 0.005)
    flat_thresholds = thresholds[flat_mask]
    flat_width = float(flat_thresholds.max() - flat_thresholds.min()) if flat_thresholds.size else 0.0
    return {
        "n_unique_probabilities": int(len(np.unique(np.round(proba, 6)))),
        "f1_optimal_threshold": optimal_threshold,
        "f1_at_optimal": optimal_f1,
        "f1_range_near_optimal": f1_range,
        "flat_interval_width": flat_width,
    }


def main() -> None:
    frame = pd.read_parquet(DATA_PATH)
    y = frame["label"].astype(int).to_numpy()
    output = {}
    for name, model_path in MODEL_PATHS.items():
        model = joblib.load(model_path)
        proba = model.predict_proba(frame[FEATURES])[:, 1]
        output[name] = evaluate_thresholds(y, proba)
    output_path = ROOT / "reports" / "threshold_brittleness.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
