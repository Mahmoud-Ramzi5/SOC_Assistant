"""Measure aggregate and per-family recall at SOC-relevant FPR budgets."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

try:
    from prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TEST_CROSS_PATH = ROOT / "data" / "processed" / "test_cross.parquet"
WARM_MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7_finetuned_warm.joblib"
BASELINE_MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7.joblib"
WARM_EVAL_PATH = ROOT / "reports" / "v3_warm_cross.json"
OUT_PATH = ROOT / "reports" / "v3_warm_recall_budget.json"
BASE_RATE = 0.001
FPR_BUDGETS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reconstruct_unsw_test_cross() -> pd.DataFrame:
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


def confusion_dict(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, int]:
    predicted = proba >= threshold
    tn = int(((y_true == 0) & ~predicted).sum())
    fp = int(((y_true == 0) & predicted).sum())
    fn = int(((y_true == 1) & ~predicted).sum())
    tp = int(((y_true == 1) & predicted).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def production_precision(tpr: float, fpr: float) -> float:
    denominator = tpr * BASE_RATE + fpr * (1.0 - BASE_RATE)
    return float(tpr * BASE_RATE / denominator) if denominator else 0.0


def nearest_fpr_threshold(normal_proba: np.ndarray, target_fpr: float) -> tuple[float, float, int]:
    unique_scores = np.unique(normal_proba)
    candidates = np.r_[np.inf, unique_scores]
    achieved = np.array([(normal_proba >= threshold).mean() for threshold in candidates])
    distance = np.abs(achieved - target_fpr)
    best_distance = distance.min()
    best = np.flatnonzero(np.isclose(distance, best_distance, rtol=0.0, atol=1e-15))
    # Prefer the lower achieved FPR when two empirical points are equally close.
    idx = int(best[np.argmin(achieved[best])])
    return float(candidates[idx]), float(achieved[idx]), int((normal_proba >= candidates[idx]).sum())


def aggregate_budget_table(y_true: np.ndarray, proba: np.ndarray) -> list[dict[str, float | int]]:
    normal = proba[y_true == 0]
    attacks = proba[y_true == 1]
    rows = []
    for target in FPR_BUDGETS:
        threshold, achieved_fpr, n_fp = nearest_fpr_threshold(normal, target)
        n_tp = int((attacks >= threshold).sum())
        recall = float(n_tp / len(attacks))
        rows.append(
            {
                "target_fpr": target,
                "achieved_fpr": achieved_fpr,
                "threshold": threshold,
                "recall": recall,
                "n_tp": n_tp,
                "n_fp": n_fp,
                "production_precision": production_precision(recall, achieved_fpr),
            }
        )
    return rows


def family_budget_table(family_series: pd.Series, y_true: np.ndarray, proba: np.ndarray) -> list[dict[str, float | int]]:
    normal = proba[family_series.str.lower().eq("normal").to_numpy()]
    rows = []
    for family in sorted(family_series.loc[~family_series.str.lower().eq("normal")].unique().tolist()):
        family_mask = family_series.eq(family).to_numpy()
        family_proba = proba[family_mask]
        threshold, achieved_fpr, _ = nearest_fpr_threshold(normal, 0.01)
        n_detected = int((family_proba >= threshold).sum())
        rows.append(
            {
                "family": family,
                "n_rows": int(len(family_proba)),
                "threshold": threshold,
                "achieved_fpr": achieved_fpr,
                "recall_at_fpr_0.01": float(n_detected / len(family_proba)),
                "n_detected": n_detected,
            }
        )
    return rows


def main() -> None:
    test_cross = pd.read_parquet(TEST_CROSS_PATH).reset_index(drop=True)
    reconstructed = reconstruct_unsw_test_cross()
    expected = reconstructed[FEATURES + [LABEL]].reset_index(drop=True)
    if not expected.equals(test_cross):
        mismatch = np.flatnonzero(~(expected == test_cross).all(axis=1))
        first = int(mismatch[0]) if len(mismatch) else None
        raise AssertionError(f"reconstruction mismatch at index {first}")

    warm = joblib.load(WARM_MODEL_PATH)
    baseline = joblib.load(BASELINE_MODEL_PATH)
    X = reconstructed[FEATURES]
    y_true = reconstructed[LABEL].astype(int).to_numpy()
    family_series = reconstructed["raw_label"].astype(str).str.strip()
    warm_proba = warm.predict_proba(X)[:, 1]
    baseline_proba = baseline.predict_proba(X)[:, 1]

    expected_warm_confusion = json.loads(WARM_EVAL_PATH.read_text(encoding="utf-8"))["confusion_matrix"]
    actual_warm_confusion = confusion_dict(y_true, warm_proba, 0.5)
    if actual_warm_confusion != expected_warm_confusion:
        raise AssertionError(
            f"warm threshold-0.5 confusion mismatch: actual={actual_warm_confusion} expected={expected_warm_confusion}"
        )

    warm_budget = aggregate_budget_table(y_true, warm_proba)
    baseline_budget = aggregate_budget_table(y_true, baseline_proba)
    warm_family = family_budget_table(family_series, y_true, warm_proba)
    baseline_family = family_budget_table(family_series, y_true, baseline_proba)
    baseline_by_family = {row["family"]: row for row in baseline_family}
    for row in warm_family:
        base = baseline_by_family[row["family"]]
        row["baseline_recall_at_fpr_0.01"] = base["recall_at_fpr_0.01"]
        row["delta_vs_v7_recall_at_fpr_0.01"] = row["recall_at_fpr_0.01"] - base["recall_at_fpr_0.01"]
        row["baseline_n_detected_at_fpr_0.01"] = base["n_detected"]

    result = {
        "base_rate": BASE_RATE,
        "fpr_budgets": FPR_BUDGETS,
        "reconstruction": {
            "row_by_row_match": True,
            "rows": int(len(reconstructed)),
            "test_cross_sha256": sha256(TEST_CROSS_PATH),
        },
        "warm_threshold_0_5_confusion": actual_warm_confusion,
        "aggregate": {
            "n_attack": int((y_true == 1).sum()),
            "n_normal": int((y_true == 0).sum()),
            "warm": {
                "auc": float(roc_auc_score(y_true, warm_proba)),
                "budgets": warm_budget,
            },
            "v7_baseline": {
                "auc": float(roc_auc_score(y_true, baseline_proba)),
                "budgets": baseline_budget,
            },
        },
        "per_family_fpr_0_01": warm_family,
        "model_sha256": {
            "warm": sha256(WARM_MODEL_PATH),
            "v7_baseline": sha256(BASELINE_MODEL_PATH),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
