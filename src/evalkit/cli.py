"""Command-line runner for the binary SOC evaluation harness."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from typing import Sequence

import joblib
import pandas as pd
from sklearn import __version__ as skl_ver

from .metrics import evaluate

FALLBACK_FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
BENIGN = {"benign", "normal", "0", "false", "negative"}


def sha256(path: str, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_frame(path: str) -> pd.DataFrame:
    """Load a supported CSV, JSON Lines, or JSON data file."""
    p = path.lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith(".csv"):
        return pd.read_csv(path)
    if p.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if p.endswith(".json"):
        return pd.read_json(path)
    raise SystemExit(f"unsupported file type: {path}")


def resolve_positive(classes: Sequence[object], positive_label: str | None) -> tuple[int, list[str]]:
    """Resolve the positive-class probability column without assuming class order."""
    class_names = [str(c) for c in classes]
    if len(class_names) != 2:
        raise SystemExit(f"binary model required; got classes={class_names}")
    if positive_label is not None:
        if positive_label not in class_names:
            raise SystemExit(f"--positive-label {positive_label!r} not in {class_names}")
        return class_names.index(positive_label), class_names
    non_benign = [i for i, c in enumerate(class_names) if c.strip().lower() not in BENIGN]
    if len(non_benign) == 1:
        return non_benign[0], class_names
    raise SystemExit(f"cannot infer positive class from {class_names}; pass --positive-label")


def main(argv: Sequence[str] | None = None) -> int:
    """Run evaluation, write JSON, print a compact summary, and enforce optional gates."""
    ap = argparse.ArgumentParser(description="Evaluate a binary SOC pipeline on a held-out set.")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/soc_model.joblib")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--positive-label", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--precision-floor", type=float, default=None)
    ap.add_argument("--recall-floor", type=float, default=None)
    ap.add_argument("--daily-flows", type=int, default=None)
    ap.add_argument("--base-rate", type=float, default=None)
    ap.add_argument("--production-precision-floor", type=float, default=None)
    ap.add_argument("--calibrator", default=None)
    ap.add_argument("--out", default="eval_report.json")
    ap.add_argument("--min-recall", type=float, default=None)
    ap.add_argument("--min-precision", type=float, default=None)
    ap.add_argument("--min-auc", type=float, default=None)
    args = ap.parse_args(argv)

    pipe = joblib.load(args.model)
    df = load_frame(args.data)

    if args.label_col not in df.columns:
        raise SystemExit(f"label column {args.label_col!r} missing; have {list(df.columns)[:20]}")

    y_raw = df.pop(args.label_col).astype(str).str.strip().str.lower()
    y = y_raw.apply(lambda v: 0 if v in BENIGN else 1).to_numpy()

    expected = list(getattr(pipe, "feature_names_in_", FALLBACK_FEATURES))
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise SystemExit(f"missing required features: {missing}")

    pos_idx, classes = resolve_positive(pipe.classes_, args.positive_label)
    proba = pipe.predict_proba(df[expected])[:, pos_idx]
    if args.calibrator is not None:
        calibrator = joblib.load(args.calibrator)
        if hasattr(calibrator, "predict_proba"):
            proba = calibrator.predict_proba(proba.reshape(-1, 1))[:, 1]
        else:
            proba = calibrator.predict(proba)

    report = evaluate(
        y,
        proba,
        threshold=args.threshold,
        precision_floor=args.precision_floor,
        recall_floor=args.recall_floor,
        daily_flows=args.daily_flows,
        base_rate=args.base_rate,
        production_precision_floor=args.production_precision_floor,
    )
    report["provenance"] = {
        "model_path": os.path.abspath(args.model),
        "model_sha256": sha256(args.model),
        "data_path": os.path.abspath(args.data),
        "data_sha256": sha256(args.data),
        "sklearn": skl_ver,
        "python": platform.python_version(),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_classes": classes,
        "positive_class": classes[pos_idx],
        "features_used": expected,
    }
    if args.calibrator is not None:
        report["provenance"]["calibrator_path"] = os.path.abspath(args.calibrator)
        report["provenance"]["calibrator_sha256"] = sha256(args.calibrator)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps({k: report[k] for k in ("auc_roc", "brier", "ece", "mcc", "confusion_matrix", "threshold_sweep")}, indent=2))

    pos = report["classification_report"].get("1", {})
    failed = []
    if args.min_recall is not None and pos.get("recall", 0) < args.min_recall:
        failed.append("recall")
    if args.min_precision is not None and pos.get("precision", 0) < args.min_precision:
        failed.append("precision")
    if args.min_auc is not None and (report["auc_roc"] or 0) < args.min_auc:
        failed.append("auc")
    if failed:
        print(f"GATE FAILED: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
