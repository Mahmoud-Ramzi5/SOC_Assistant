"""Reconcile high-threshold operating points for the committed baseline model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from evalkit.metrics import production_precision

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "soc_model_baseline.joblib"
DATA_PATH = ROOT / "data" / "processed" / "test.parquet"
OUT_PATH = ROOT / "reports" / "reconcile_operating_point.json"
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
BASE_RATE = 0.001
DAILY_FLOWS = 10_000_000
PRODUCTION_FLOOR = 0.70


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Reconcile high-threshold operating points.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args(argv)
    model_path = Path(args.model)
    data_path = Path(args.data)
    out_path = Path(args.out)
    pipe = joblib.load(model_path)
    frame = pd.read_parquet(data_path)
    y = frame["label"].astype(int).to_numpy()
    proba = pipe.predict_proba(frame[FEATURES])[:, 1]
    observed_high = sorted(float(x) for x in np.unique(proba[proba >= 0.98]))
    print(f"unique_sorted_probability_values_ge_0.98: {observed_high}")
    try:
        n_trees = len(pipe.named_steps["classifier"].estimators_)
        assert n_trees == 100, f"expected 100 trees, got {n_trees}"
    except (AttributeError, AssertionError):
        n_trees = locals().get("n_trees", "unknown")
        raise SystemExit(f"model structure unexpected: n_trees={n_trees}")

    thresholds = sorted(np.unique(proba[proba >= 0.98]).tolist())
    threshold_rows = []
    qualifying_rows = []
    for threshold in thresholds:
        yhat = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        test_precision = precision_score(y, yhat, zero_division=0)
        test_recall = recall_score(y, yhat, zero_division=0)
        test_f1 = f1_score(y, yhat, zero_division=0)
        production = production_precision(
            test_precision,
            test_recall,
            int((y == 1).sum()),
            int((y == 0).sum()),
            BASE_RATE,
        )
        row = {
            "threshold": float(threshold),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "test_precision": float(test_precision),
            "test_recall": float(test_recall),
            "test_f1": float(test_f1),
            "production_precision": production["production_precision"],
            "production_recall": production["tpr"],
            "production_f1": production["production_f1"],
        }
        threshold_rows.append(row)
        print(
            f"threshold={threshold:.12f} TP={tp} FP={fp} FN={fn} TN={tn} "
            f"test_precision={test_precision:.12f} test_recall={test_recall:.12f} test_f1={test_f1:.12f} "
            f"production_precision={production['production_precision']:.12f} "
            f"production_recall={production['tpr']:.12f} production_f1={production['production_f1']:.12f} "
            f"TP_per_day={DAILY_FLOWS * BASE_RATE * test_recall:.12f} "
            f"FP_per_day={DAILY_FLOWS * (1 - BASE_RATE) * (fp / (fp + tn)):.12f}"
        )
        if production["production_precision"] >= PRODUCTION_FLOOR:
            row["TP_per_day"] = DAILY_FLOWS * BASE_RATE * test_recall
            row["FP_per_day"] = DAILY_FLOWS * (1 - BASE_RATE) * (fp / (fp + tn))
            qualifying_rows.append(row)
            print(
                f"qualifying threshold={threshold:.12f}"
            )

    if not qualifying_rows:
        raise SystemExit("no threshold satisfies production_precision >= 0.70")
    best_f1 = max(qualifying_rows, key=lambda row: row["production_f1"])
    best_recall = max(qualifying_rows, key=lambda row: row["production_recall"])
    best_precision_floor = max(qualifying_rows, key=lambda row: row["threshold"])
    print(f"max_production_f1_threshold={best_f1['threshold']:.12f}")
    print(f"max_production_recall_threshold={best_recall['threshold']:.12f}")
    print(f"max_production_precision_floor_threshold={best_precision_floor['threshold']:.12f}")
    report = {
        "model": str(model_path),
        "data": str(data_path),
        "base_rate": BASE_RATE,
        "daily_flows": DAILY_FLOWS,
        "production_precision_floor": PRODUCTION_FLOOR,
        "unique_sorted_probability_values_ge_0.98": observed_high,
        "thresholds": threshold_rows,
        "qualifying_thresholds": qualifying_rows,
        "production_f1_optimal": best_f1,
        "production_recall_optimal": best_recall,
        "production_precision_floor_optimal": best_precision_floor,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
