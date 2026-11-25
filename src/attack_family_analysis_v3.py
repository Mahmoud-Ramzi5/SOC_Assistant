"""Run the attack-family AUC-vs-Normal analysis for a specified v3 model."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

try:
    from prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TEST_CROSS_PATH = ROOT / "data" / "processed" / "test_cross.parquet"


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
    tn, fp, fn, tp = confusion_matrix(y_true, proba >= threshold, labels=[0, 1]).ravel().tolist()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval", required=True, dest="eval_path")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model_path = ROOT / args.model if not Path(args.model).is_absolute() else Path(args.model)
    eval_path = ROOT / args.eval_path if not Path(args.eval_path).is_absolute() else Path(args.eval_path)
    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)

    test_cross = pd.read_parquet(TEST_CROSS_PATH).reset_index(drop=True)
    reconstructed = reconstruct_unsw_test_cross()
    expected = reconstructed[FEATURES + [LABEL]].reset_index(drop=True)
    if not expected.equals(test_cross):
        mismatch = np.flatnonzero(~(expected == test_cross).all(axis=1))
        first = int(mismatch[0]) if len(mismatch) else None
        raise AssertionError(f"reconstruction mismatch at index {first}")

    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    operating_threshold = float(evaluation["threshold_sweep"]["production_f1_optimal"]["threshold"])
    model = joblib.load(model_path)
    proba = model.predict_proba(reconstructed[FEATURES])[:, 1]
    y_true = reconstructed[LABEL].astype(int).to_numpy()
    family_series = reconstructed["raw_label"].astype(str).str.strip()
    normal_mask = family_series.str.lower().eq("normal")
    normal_proba = proba[normal_mask.to_numpy()]

    families: list[dict[str, object]] = []
    for family in sorted(family_series.loc[~normal_mask].unique().tolist()):
        mask = family_series.eq(family).to_numpy()
        family_proba = proba[mask]
        n_rows = int(mask.sum())
        families.append(
            {
                "family": family,
                "n_rows": n_rows,
                "auc_vs_normal": float(
                    roc_auc_score(
                        np.r_[np.ones(n_rows), np.zeros(len(normal_proba))],
                        np.r_[family_proba, normal_proba],
                    )
                ),
                "n_detected_at_operating_threshold": int((family_proba >= operating_threshold).sum()),
                "recall_at_operating_threshold": float((family_proba >= operating_threshold).mean()),
                "mean_proba": float(family_proba.mean()),
                "p99_proba": float(np.quantile(family_proba, 0.99)),
            }
        )

    result = {
        "model": str(model_path.relative_to(ROOT)),
        "model_sha256": sha256(model_path),
        "evaluation": str(eval_path.relative_to(ROOT)),
        "operating_threshold": operating_threshold,
        "reconstruction": {
            "row_by_row_match": True,
            "reconstructed_rows": int(len(reconstructed)),
            "test_cross_rows": int(len(test_cross)),
        },
        "confusion_at_operating_threshold": confusion_dict(y_true, proba, operating_threshold),
        "families": families,
        "aggregate_auc_vs_normal": float(roc_auc_score(y_true, proba)),
        "n_normal": int(normal_mask.sum()),
        "normal_fpr_at_operating_threshold": float((normal_proba >= operating_threshold).mean()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
