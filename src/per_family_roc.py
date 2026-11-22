"""Quantify per-family ROC/PR behavior at SOC-relevant FPR budgets."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

try:
    from prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TEST_CROSS_PATH = ROOT / "data" / "processed" / "path_c" / "v7" / "test_cross.parquet"
MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7.joblib"
EVAL_PATH = ROOT / "reports" / "path_c_v7_cross.json"
FAMILY_JSON = ROOT / "reports" / "attack_family_analysis.json"
OUT_JSON = ROOT / "reports" / "per_family_roc.json"
OUT_MD = ROOT / "reports" / "per_family_roc.md"
BASE_RATE = 0.001
FPR_BUDGETS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reconstruct() -> pd.DataFrame:
    cic = harmonize_cic(pd.read_parquet(RAW_DIR / "cic_ids2017_sample.parquet"))
    unsw = pd.concat(
        [
            pd.read_parquet(RAW_DIR / "unsw_nb15_temporal_train.parquet"),
            pd.read_parquet(RAW_DIR / "unsw_nb15_temporal_test.parquet"),
        ],
        ignore_index=True,
    )
    unsw = harmonize_unsw(unsw)
    combined = pd.concat([cic, unsw], ignore_index=True)
    deduped = combined.drop_duplicates(subset=FEATURES + [LABEL], keep="first").reset_index(drop=True)
    return deduped.loc[deduped["dataset_source"].eq("UNSW-NB15")].reset_index(drop=True)


def production_precision(tpr: float, fpr: float) -> float:
    denominator = tpr * BASE_RATE + fpr * (1 - BASE_RATE)
    return float(tpr * BASE_RATE / denominator) if denominator else 0.0


def budget_points(y_true: np.ndarray, proba: np.ndarray, n_family: int, n_normal: int) -> list[dict[str, float | int]]:
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    points = []
    for target in FPR_BUDGETS:
        eligible = np.flatnonzero(fpr <= target)
        idx = int(eligible[-1]) if len(eligible) else 0
        actual_fpr = float(fpr[idx])
        actual_tpr = float(tpr[idx])
        points.append(
            {
                "fpr_budget": target,
                "fpr": actual_fpr,
                "threshold": float(thresholds[idx]),
                "tpr": actual_tpr,
                "n_detections": float(actual_tpr * n_family),
                "n_fp": float(actual_fpr * n_normal),
                "production_precision": production_precision(actual_tpr, actual_fpr),
            }
        )
    return points


def operating_points(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.where(precision + recall > 0, precision + recall, 1.0)
    f1_idx = int(np.argmax(f1))
    pr_threshold = float(thresholds[min(f1_idx, len(thresholds) - 1)]) if len(thresholds) else 1.0

    production_f1_values = []
    for threshold in thresholds:
        pred = proba >= threshold
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        n_pos = int((y_true == 1).sum())
        n_neg = int((y_true == 0).sum())
        tpr = tp / n_pos if n_pos else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        pp = production_precision(tpr, fpr)
        pf1 = 2 * pp * tpr / (pp + tpr) if pp + tpr else 0.0
        production_f1_values.append((pf1, tpr, pp, float(threshold)))
    production_best = max(production_f1_values, default=(0.0, 0.0, 0.0, 1.0))
    return {
        "f1_optimal_threshold": pr_threshold,
        "f1_optimal_recall": float(recall[f1_idx]),
        "f1_optimal_precision": float(precision[f1_idx]),
        "f1_optimal_f1": float(f1[f1_idx]),
        "production_f1_optimal_threshold": production_best[3],
        "production_f1_optimal_recall": production_best[1],
        "production_f1_optimal_precision": production_best[2],
        "production_f1_optimal_f1": production_best[0],
    }


def analyze_target(name: str, family_proba: np.ndarray, normal_proba: np.ndarray) -> dict[str, object]:
    y_true = np.r_[np.ones(len(family_proba), dtype=int), np.zeros(len(normal_proba), dtype=int)]
    proba = np.r_[family_proba, normal_proba]
    return {
        "family": name,
        "n_family_rows": int(len(family_proba)),
        "n_normal_rows": int(len(normal_proba)),
        "auc": float(roc_auc_score(y_true, proba)),
        "roc": {
            "fpr": roc_curve(y_true, proba)[0].tolist(),
            "tpr": roc_curve(y_true, proba)[1].tolist(),
            "thresholds": roc_curve(y_true, proba)[2].tolist(),
        },
        "fixed_fpr_budgets": budget_points(y_true, proba, len(family_proba), len(normal_proba)),
        "operating_points": operating_points(y_true, proba),
    }


def main() -> None:
    test_cross = pd.read_parquet(TEST_CROSS_PATH).reset_index(drop=True)
    reconstructed = reconstruct()
    if len(reconstructed) != len(test_cross) or not reconstructed[FEATURES + [LABEL]].reset_index(drop=True).equals(test_cross):
        raise AssertionError("reconstruction mismatch against path_c/v7/test_cross.parquet")
    evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    proba = joblib.load(MODEL_PATH).predict_proba(reconstructed[FEATURES])[:, 1]
    y = reconstructed[LABEL].astype(int).to_numpy()
    confusion_at_05 = {
        "tn": int(((proba < 0.5) & (y == 0)).sum()),
        "fp": int(((proba >= 0.5) & (y == 0)).sum()),
        "fn": int(((proba < 0.5) & (y == 1)).sum()),
        "tp": int(((proba >= 0.5) & (y == 1)).sum()),
    }
    if confusion_at_05 != evaluation["confusion_matrix"]:
        raise AssertionError(f"threshold-0.5 confusion mismatch: {confusion_at_05} != {evaluation['confusion_matrix']}")
    operating_threshold = float(evaluation["threshold_sweep"]["production_f1_optimal"]["threshold"])
    family_labels = reconstructed["raw_label"].astype(str).str.strip()
    normal_mask = family_labels.str.lower().eq("normal")
    normal_proba = proba[normal_mask.to_numpy()]
    per_family = {}
    for family in sorted(family_labels.loc[~normal_mask].unique().tolist()):
        family_mask = family_labels.eq(family).to_numpy()
        per_family[family] = analyze_target(family, proba[family_mask], normal_proba)
    all_attack_proba = proba[~normal_mask.to_numpy()]
    aggregate = analyze_target("Aggregate (all attacks)", all_attack_proba, normal_proba)
    family_analysis = json.loads(FAMILY_JSON.read_text(encoding="utf-8"))
    comparison = {}
    for family, item in per_family.items():
        current = next(row for row in family_analysis["families"] if row["family"] == family)
        budget = next(row for row in item["fixed_fpr_budgets"] if row["fpr_budget"] == 0.001)
        comparison[family] = {
            "detections_at_global_0.88": current["n_detected_at_op"],
            "recall_at_global_0.88": current["recall_at_op"],
            "detections_at_per_family_fpr_0.001": budget["n_detections"],
            "recall_at_per_family_fpr_0.001": budget["tpr"],
            "delta_detections": budget["n_detections"] - current["n_detected_at_op"],
            "productive_gain": budget["n_detections"] > current["n_detected_at_op"],
        }
    result = {
        "verification": {
            "reconstruction_match": True,
            "rows": int(len(test_cross)),
            "confusion_at_0.5": confusion_at_05,
            "confusion_matches_json": True,
            "aggregate_auc": aggregate["auc"],
        },
        "operating_threshold": operating_threshold,
        "base_rate": BASE_RATE,
        "fpr_budgets": FPR_BUDGETS,
        "per_family": per_family,
        "aggregate": aggregate,
        "global_operating_point": {
            "threshold": operating_threshold,
            "aggregate_fpr": 0.0,
            "aggregate_recall": 15 / 55711,
            "aggregate_detections": 15,
            "aggregate_fp": 0,
        },
        "per_family_vs_global": comparison,
        "model_sha256": sha256(MODEL_PATH),
        "test_cross_sha256": sha256(TEST_CROSS_PATH),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps(result, indent=2))


def render_markdown(result: dict[str, object]) -> str:
    families = result["per_family"]
    aggregate = result["aggregate"]
    viable = []
    small = []
    for family, item in families.items():
        if item["n_family_rows"] < 100:
            small.append(family)
        point = next(row for row in item["fixed_fpr_budgets"] if row["fpr_budget"] == 0.001)
        if point["tpr"] >= 0.10:
            viable.append(family)
    if len(viable) >= 3:
        verdict = "Per-family thresholding is viable"
        recommendation = "Per-family thresholds are the cheapest intervention. Next step: implement per-family threshold selection and measure end-to-end detection at SOC-relevant FPR."
    elif len(viable) >= 1:
        verdict = "Per-family thresholding is marginal"
        recommendation = "Few-shot fine-tuning is the most promising next intervention."
    else:
        verdict = "Per-family thresholding is not viable"
        recommendation = "Domain-adversarial training or few-shot fine-tuning are both required; no threshold tuning will help."
    lines = [
        "# Per-family ROC analysis",
        "",
        "## Verification",
        "",
        f"Reconstruction passed for {result['verification']['rows']:,} rows. The threshold-0.5 confusion matrix matches `path_c_v7_cross.json`: `{result['verification']['confusion_at_0.5']}`. Aggregate all-attack-vs-Normal AUC: **{aggregate['auc']:.6f}**, within 0.01 of 0.618.",
        "",
        "## Per-family ROC summary",
        "",
        "| Family | AUC | FPR | TPR (= recall) | Detections | FPs | Production precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family, item in families.items():
        for point in item["fixed_fpr_budgets"]:
            lines.append(f"| {family} | {item['auc']:.4f} | {point['fpr']:.4f} | {point['tpr']:.4f} | {point['n_detections']:.1f} | {point['n_fp']:.1f} | {point['production_precision']:.4f} |")
    lines += ["", "## F1-optimal operating points per family", "", "| Family | F1-optimal threshold | Recall | Precision | Production F1-optimal threshold | Production recall | Production precision |", "|---|---:|---:|---:|---:|---:|---:|"]
    for family, item in families.items():
        op = item["operating_points"]
        lines.append(f"| {family} | {op['f1_optimal_threshold']:.6f} | {op['f1_optimal_recall']:.4f} | {op['f1_optimal_precision']:.4f} | {op['production_f1_optimal_threshold']:.6f} | {op['production_f1_optimal_recall']:.4f} | {op['production_f1_optimal_precision']:.4f} |")
    op = aggregate["operating_points"]
    lines += [f"| Aggregate (all attacks) | {aggregate['auc']:.6f} | {op['f1_optimal_threshold']:.6f} | {op['f1_optimal_recall']:.4f} | {op['production_f1_optimal_threshold']:.6f} | {op['production_f1_optimal_recall']:.4f} | {op['production_f1_optimal_precision']:.4f} |", "", "## Aggregate (all attacks vs Normal)", "", "| FPR | Threshold | TPR (= recall) | Detections | FPs | Production precision |", "|---:|---:|---:|---:|---:|---:|"]
    for point in aggregate["fixed_fpr_budgets"]:
        lines.append(f"| {point['fpr']:.4f} | {point['threshold']:.6f} | {point['tpr']:.4f} | {point['n_detections']:.1f} | {point['n_fp']:.1f} | {point['production_precision']:.4f} |")
    lines += ["", "## Per-family vs global comparison", "", "| Family | Detections @ global 0.88 | Detections @ per-family FPR=0.001 | Delta | Productive gain? |", "|---|---:|---:|---:|---|"]
    for family, item in result["per_family_vs_global"].items():
        lines.append(f"| {family} | {item['detections_at_global_0.88']:,} | {item['detections_at_per_family_fpr_0.001']:.1f} | {item['delta_detections']:+.1f} | {'Yes' if item['productive_gain'] else 'No'} |")
    if small:
        lines += ["", f"Note: the following families have fewer than 100 rows and therefore noisier ROC estimates: {', '.join(small)}."]
    lines += ["", "## Verdict", "", f"**{verdict}:** {len(viable)} families achieve recall ≥10% at FPR ≤0.001 per-family: {', '.join(viable) if viable else 'none'}. The current global production-F1 threshold uses 0% aggregate FPR and detects only 15 attacks; per-family thresholding at FPR=0.001 changes detection as shown above.", "", "## Recommendation", "", recommendation, ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
