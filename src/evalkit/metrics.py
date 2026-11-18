"""Pure, side-effect-free metric computation. No file I/O."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)


def _py(o: Any) -> Any:
    """Recursively cast NumPy scalars and arrays to JSON-safe Python types."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def expected_calibration_error(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> float:
    """Return the equal-width expected calibration error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(proba, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not np.any(m):
            continue
        conf = proba[m].mean()
        acc = (y_true[m] == 1).mean()
        ece += (m.sum() / len(y_true)) * abs(acc - conf)
    return float(ece)


def production_precision(
    precision: float, recall: float, n_pos: int, n_neg: int, base_rate: float
) -> dict[str, float]:
    """Return production-base-rate precision/recall/F1 for an operating point."""
    tpr = float(recall)
    if precision <= 0:
        fpr = 1.0 if tpr > 0 else 0.0
    elif precision >= 1:
        fpr = 0.0
    elif n_neg > 0:
        fpr = (tpr * n_pos * (1.0 / precision - 1.0)) / n_neg
    else:
        fpr = 0.0
    denom = tpr * base_rate + fpr * (1.0 - base_rate)
    pp = (tpr * base_rate) / denom if denom > 0 else 0.0
    production_f1 = 2 * pp * tpr / (pp + tpr) if (pp + tpr) > 0 else 0.0
    return {
        "tpr": tpr,
        "fpr": float(fpr),
        "production_precision": float(pp),
        "production_f1": float(production_f1),
    }


def sweep_thresholds(
    y_true: np.ndarray,
    proba: np.ndarray,
    precision_floor: float | None = None,
    recall_floor: float | None = None,
    *,
    production_precision_floor: float | None = None,
    base_rate: float | None = None,
    n_pos: int = 0,
    n_neg: int = 0,
) -> dict[str, dict[str, float]]:
    """Find the best F1 threshold and optional precision/recall-constrained thresholds."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(prec), where=denom > 0)
    out: dict[str, dict[str, float]] = {}
    if len(thr) == 0:
        return out
    i = int(np.argmax(f1))
    out["f1_optimal"] = {
        "threshold": float(thr[i]),
        "precision": float(prec[i]),
        "recall": float(rec[i]),
        "f1": float(f1[i]),
    }
    if precision_floor is not None:
        m = prec >= precision_floor
        if m.any():
            j = int(np.argmax(np.where(m, rec, -1.0)))
            out["precision_floor_optimal"] = {
                "threshold": float(thr[j]),
                "precision": float(prec[j]),
                "recall": float(rec[j]),
                "f1": float(f1[j]),
            }
    if recall_floor is not None:
        m = rec >= recall_floor
        if m.any():
            j = int(np.argmax(np.where(m, prec, -1.0)))
            out["recall_floor_optimal"] = {
                "threshold": float(thr[j]),
                "precision": float(prec[j]),
                "recall": float(rec[j]),
                "f1": float(f1[j]),
            }
    if base_rate is not None:
        for operating_point in out.values():
            operating_point["production"] = production_precision(
                operating_point["precision"],
                operating_point["recall"],
                n_pos,
                n_neg,
                base_rate,
            )
    if production_precision_floor is not None and base_rate is not None:
        candidates = []
        for k in range(len(thr)):
            production = production_precision(
                float(prec[k]),
                float(rec[k]),
                n_pos,
                n_neg,
                base_rate,
            )
            if production["production_precision"] >= production_precision_floor:
                candidates.append((float(thr[k]), k, production))
        if candidates:
            _, k, production = max(candidates, key=lambda item: item[0])
            out["production_precision_floor_optimal"] = {
                "threshold": float(thr[k]),
                "test_precision": float(prec[k]),
                "test_recall": float(rec[k]),
                "test_f1": float(f1[k]),
                "production_precision": production["production_precision"],
                "production_recall": production["tpr"],
                "production_f1": production["production_f1"],
            }
        else:
            out["production_precision_floor_optimal"] = None
        if candidates:
            _, k, production = max(candidates, key=lambda item: item[2]["production_f1"])
            out["production_f1_optimal"] = {
                "threshold": float(thr[k]),
                "test_precision": float(prec[k]),
                "test_recall": float(rec[k]),
                "test_f1": float(f1[k]),
                "production_precision": production["production_precision"],
                "production_recall": production["tpr"],
                "production_f1": production["production_f1"],
            }
        else:
            out["production_f1_optimal"] = None
    return out


def evaluate(
    y_true: Any,
    proba: Any,
    *,
    threshold: float = 0.5,
    precision_floor: float | None = None,
    recall_floor: float | None = None,
    daily_flows: int | None = None,
    base_rate: float | None = None,
    production_precision_floor: float | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute classification, calibration, threshold, and optional projection metrics."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    yhat = (proba >= threshold).astype(int)

    report = classification_report(y_true, yhat, output_dict=True, zero_division=0)
    cm_norm = confusion_matrix(y_true, yhat, labels=[0, 1], normalize="true")
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()

    result: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "class_balance": {"neg": int((y_true == 0).sum()), "pos": int((y_true == 1).sum())},
        "threshold": float(threshold),
        "auc_roc": float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else None,
        "brier": float(brier_score_loss(y_true, proba)),
        "ece": expected_calibration_error(y_true, proba, n_bins),
        "mcc": float(matthews_corrcoef(y_true, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, yhat)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "confusion_matrix_normalized": cm_norm.tolist(),
        "classification_report": report,
        "threshold_sweep": sweep_thresholds(
            y_true,
            proba,
            precision_floor,
            recall_floor,
            production_precision_floor=production_precision_floor,
            base_rate=base_rate,
            n_pos=int((y_true == 1).sum()),
            n_neg=int((y_true == 0).sum()),
        ),
    }
    if daily_flows is not None and base_rate is not None:
        pos_day = daily_flows * base_rate
        neg_day = daily_flows - pos_day
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        result["projection"] = {
            "daily_flows": int(daily_flows),
            "base_rate": float(base_rate),
            "true_positives_per_day": float(pos_day * tpr),
            "false_positives_per_day": float(neg_day * fpr),
            "total_alerts_per_day": float(pos_day * tpr + neg_day * fpr),
        }
    return _py(result)
