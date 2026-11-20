"""Quantify operating-point false-positive fragility across RF and GBMs."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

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
BASE_RATE = 0.001
DAILY_FLOWS = 10_000_000
N_POS = 2470
N_NEG = 12428


def apply_calibrator(calibrator, raw):
    raw = np.asarray(raw, dtype=float)
    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
    return np.asarray(calibrator.predict(raw), dtype=float)


def production_f1(y, proba, threshold):
    yhat = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    recall = recall_score(y, yhat, zero_division=0)
    precision = precision_score(y, yhat, zero_division=0)
    tpr = tp / N_POS
    fpr = fp / N_NEG
    pp = (tpr * BASE_RATE) / (tpr * BASE_RATE + fpr * (1 - BASE_RATE)) if (tpr * BASE_RATE + fpr * (1 - BASE_RATE)) > 0 else 0.0
    f1 = 2 * pp * tpr / (pp + tpr) if pp + tpr > 0 else 0.0
    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "production_f1": float(f1),
    }, (int(tn), int(fp), int(fn), int(tp))


def max_allowable_fp(n_tp, n_fn, n_tn, n_fp):
    n_neg = n_tn + n_fp
    tp_rate = n_tp / (n_tp + n_fn)
    fp_rate_max = tp_rate * 0.001 * 0.15 / (0.85 * 0.999)
    max_fp = int(np.floor(fp_rate_max * n_neg))
    assert 0 <= max_fp <= n_neg, (max_fp, n_neg, tp_rate, fp_rate_max)
    return max_fp, fp_rate_max


def main():
    frame = pd.read_parquet(DATA_PATH)
    y = frame["label"].astype(int).to_numpy()
    specs = {
        "balanced_subsample": {
            "model": ROOT / "models" / "soc_model_balanced_subsample.joblib",
            "calibrator": ROOT / "models" / "calibrator_isotonic.joblib",
            "threshold_report": ROOT / "reports" / "calibrated_isotonic.json",
        },
        "hgb": {
            "model": ROOT / "models" / "soc_model_hgb.joblib",
            "calibrator": None,
            "threshold_report": ROOT / "reports" / "baseline_hgb.json",
        },
        "xgb": {
            "model": ROOT / "models" / "soc_model_xgb.joblib",
            "calibrator": None,
            "threshold_report": ROOT / "reports" / "baseline_xgb.json",
        },
    }
    output = {}
    for name, spec in specs.items():
        model = joblib.load(spec["model"])
        raw = model.predict_proba(frame[FEATURES])[:, 1]
        proba = raw if spec["calibrator"] is None else apply_calibrator(joblib.load(spec["calibrator"]), raw)
        threshold = json.loads(spec["threshold_report"].read_text())["threshold_sweep"]["production_f1_optimal"]["threshold"]
        operating, cm = production_f1(y, proba, threshold)
        tn, fp, fn, tp = cm
        at_minus = {}
        for delta in (0.05, 0.1):
            at_minus[f"at_threshold_minus_{str(delta).replace('.', '_')}"] = production_f1(y, proba, threshold - delta)[0]
        output[name] = {
            "production_f1_opt_threshold": float(threshold),
            "false_positive_indices": frame.index[proba >= threshold][y[proba >= threshold] == 0].tolist(),
            "n_tp": tp,
            "n_fp": fp,
            "n_fn": fn,
            "n_tn": tn,
            "production_precision": operating["precision"],
            "max_allowable_fp_for_85pct": max_allowable_fp(tp, fn, tn, fp)[0],
            "max_allowable_fp_as_daily_rate": max_allowable_fp(tp, fn, tn, fp)[1] * DAILY_FLOWS * (1 - 0.001),
            "max_allowable_fp_as_daily_rate_label": "false positives per day at 10M flows, 0.1% base rate",
            "passes_85pct_gate": fp <= max_allowable_fp(tp, fn, tn, fp)[0],
            **at_minus,
        }
    out_path = ROOT / "reports" / "fragility_analysis.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
