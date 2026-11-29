"""Compare LogisticRegression with RF at a matched-recall operating point."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "test.parquet"
MODEL_PATH = ROOT / "models" / "soc_model_lr.joblib"
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
TARGET_RECALL = 0.8927125506072875
BASE_RATE = 0.001


def main():
    frame = pd.read_parquet(DATA_PATH)
    y = frame["label"].astype(int).to_numpy()
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(frame[FEATURES])[:, 1]
    thresholds = np.unique(proba)
    candidates = []
    for threshold in thresholds:
        yhat = proba >= threshold
        recall = recall_score(y, yhat, zero_division=0)
        precision = precision_score(y, yhat, zero_division=0)
        f1 = f1_score(y, yhat, zero_division=0)
        tp = int(((y == 1) & yhat).sum())
        fp = int(((y == 0) & yhat).sum())
        tpr = tp / int((y == 1).sum())
        fpr = fp / int((y == 0).sum())
        production_precision = (tpr * BASE_RATE) / (tpr * BASE_RATE + fpr * (1 - BASE_RATE)) if tpr * BASE_RATE + fpr * (1 - BASE_RATE) > 0 else 0.0
        candidates.append((abs(recall - TARGET_RECALL), -recall, threshold, recall, precision, f1, production_precision))
    _, _, threshold, recall, precision, f1, production_precision = min(candidates)
    report = {
        "target_recall": TARGET_RECALL,
        "lr_threshold_at_matched_recall": float(threshold),
        "lr_recall_at_that_threshold": float(recall),
        "lr_precision_at_that_threshold": float(precision),
        "lr_test_f1_at_that_threshold": float(f1),
        "lr_production_precision_at_that_threshold": float(production_precision),
    }
    out_path = ROOT / "reports" / "lr_fair_comparison.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
