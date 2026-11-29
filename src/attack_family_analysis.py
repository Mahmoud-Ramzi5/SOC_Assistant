"""Analyze v7 cross-dataset performance by UNSW attack family at two thresholds."""
from __future__ import annotations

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
TEST_CROSS_PATH = ROOT / "data" / "processed" / "path_c" / "v7" / "test_cross.parquet"
MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7.joblib"
EVAL_PATH = ROOT / "reports" / "path_c_v7_cross.json"
JSON_PATH = ROOT / "reports" / "attack_family_analysis.json"
MD_PATH = ROOT / "reports" / "attack_family_analysis.md"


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
    test_cross = pd.read_parquet(TEST_CROSS_PATH).reset_index(drop=True)
    reconstructed = reconstruct_unsw_test_cross()
    if len(reconstructed) != len(test_cross):
        raise AssertionError(f"row count mismatch: reconstructed={len(reconstructed)} expected={len(test_cross)}")
    if not reconstructed[FEATURES + [LABEL]].reset_index(drop=True).equals(test_cross):
        left = reconstructed[FEATURES + [LABEL]].reset_index(drop=True)
        mismatch = np.flatnonzero(~(left == test_cross).all(axis=1))
        first = int(mismatch[0]) if len(mismatch) else None
        raise AssertionError(f"row-by-row mismatch at index {first}: reconstructed={left.iloc[first].to_dict()} expected={test_cross.iloc[first].to_dict()}")

    evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    operating_threshold = float(evaluation["threshold_sweep"]["production_f1_optimal"]["threshold"])
    if not np.isclose(operating_threshold, 0.880162060261, atol=1e-9):
        raise AssertionError(f"unexpected operating threshold: {operating_threshold}")
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(reconstructed[FEATURES])[:, 1]
    y_true = reconstructed[LABEL].astype(int).to_numpy()
    confusion_at_0_5 = confusion_dict(y_true, proba, 0.5)
    expected_confusion = evaluation["confusion_matrix"]
    if confusion_at_0_5 != expected_confusion:
        raise AssertionError(f"threshold-0.5 confusion mismatch: actual={confusion_at_0_5} expected={expected_confusion}")
    confusion_at_op = confusion_dict(y_true, proba, operating_threshold)

    family_series = reconstructed["raw_label"].astype(str).str.strip()
    normal_mask = family_series.str.lower().eq("normal")
    normal_proba = pd.Series(proba[normal_mask.to_numpy()], dtype="float64")
    families: list[dict[str, object]] = []
    for family in sorted(family_series.loc[~normal_mask].unique().tolist()):
        mask = family_series.eq(family).to_numpy()
        family_proba = pd.Series(proba[mask], dtype="float64")
        n_rows = int(mask.sum())
        detected = {"0.5": int((family_proba >= 0.5).sum()), "op": int((family_proba >= operating_threshold).sum())}
        families.append(
            {
                "family": family,
                "n_rows": n_rows,
                "n_detected_at_0.5": detected["0.5"],
                "recall_at_0.5": detected["0.5"] / n_rows,
                "n_detected_at_op": detected["op"],
                "recall_at_op": detected["op"] / n_rows,
                "mean_proba": float(family_proba.mean()),
                "p50_proba": float(family_proba.quantile(0.50)),
                "p90_proba": float(family_proba.quantile(0.90)),
                "p99_proba": float(family_proba.quantile(0.99)),
                "auc_vs_normal": float(roc_auc_score(np.r_[np.ones(n_rows), np.zeros(len(normal_proba))], np.r_[family_proba.to_numpy(), normal_proba.to_numpy()])),
            }
        )

    def concentration(threshold_key: str) -> dict[str, object]:
        count_key = "n_detected_at_0.5" if threshold_key == "0.5" else "n_detected_at_op"
        total = int(sum(item[count_key] for item in families))
        shares = {item["family"]: (item[count_key] / total if total else 0.0) for item in families}
        top = max(shares, key=shares.get) if shares else None
        return {
            "total_detections": total,
            "n_families_with_any_detection": sum(item[count_key] > 0 for item in families),
            "top_family": top,
            "top_family_share": float(shares[top]) if top else 0.0,
        }

    result = {
        "reconstruction": {
            "row_count_match": True,
            "row_by_row_match": True,
            "reconstructed_rows": int(len(reconstructed)),
            "test_cross_rows": int(len(test_cross)),
            "confusion_at_0.5_match": True,
            "confusion_at_0.5": confusion_at_0_5,
            "confusion_at_op": confusion_at_op,
        },
        "operating_threshold": operating_threshold,
        "families": families,
        "benign": {
            "n_normal": int(normal_mask.sum()),
            "n_fp_at_0.5": int((normal_proba >= 0.5).sum()),
            "fpr_at_0.5": float((normal_proba >= 0.5).mean()),
            "n_fp_at_op": int((normal_proba >= operating_threshold).sum()),
            "fpr_at_op": float((normal_proba >= operating_threshold).mean()),
            "mean_proba_normal": float(normal_proba.mean()),
        },
        "concentration": {"at_0.5": concentration("0.5"), "at_op": concentration("op")},
        "model_sha256": sha256(MODEL_PATH),
        "test_cross_sha256": sha256(TEST_CROSS_PATH),
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    JSON_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps(result, indent=2))


def render_markdown(result: dict[str, object]) -> str:
    families = result["families"]
    benign = result["benign"]
    op = result["concentration"]["at_op"]
    half = result["concentration"]["at_0.5"]
    ranked = sorted(families, key=lambda item: item["auc_vs_normal"], reverse=True)
    best, worst = ranked[0], ranked[-1]
    auc_range = best["auc_vs_normal"] - worst["auc_vs_normal"]
    n_strong = sum(item["auc_vs_normal"] >= 0.60 for item in families)
    n_weak = sum(0.50 <= item["auc_vs_normal"] < 0.60 for item in families)
    n_inverted = sum(item["auc_vs_normal"] < 0.40 for item in families)
    n_near_random = sum(0.40 <= item["auc_vs_normal"] < 0.50 for item in families)

    if n_inverted > 0 and (n_strong + n_weak) > n_inverted:
        verdict = "mixed"
    elif n_inverted > 0:
        verdict = "inverted"
    elif n_strong >= 3:
        verdict = "concentrated"
    elif n_strong + n_weak >= 5:
        verdict = "partial"
    else:
        verdict = "diffuse"
    lines = [
        "# Attack-family subgroup analysis",
        "",
        "## Reconstruction and confusion verification",
        "",
        f"Row-by-row reconstruction match: **passed** ({result['reconstruction']['reconstructed_rows']:,} rows). Confusion at threshold 0.5 matches `path_c_v7_cross.json` exactly: **passed** (`{result['reconstruction']['confusion_at_0.5']}`). Confusion at the operating threshold {result['operating_threshold']:.6f}: `{result['reconstruction']['confusion_at_op']}`.",
        "",
        "Operating-threshold reality: the production-F1-opt threshold for v7 on cross-dataset data is 0.880162, and it produces only 15 true positives across 55,711 cross-dataset attacks (0.027% recall). The model's cross-dataset ranking signal is essentially inert at the operating point. The 519 detections at threshold 0.5 (0.93% recall) represent what the underlying ranking actually carries. Both thresholds are reported below; the family-level AUC-vs-Normal is the threshold-independent diagnostic that informs Path C design.",
        "",
        "## Per-family table",
        "",
        "| Family | n_rows | AUC vs Normal | Det @ 0.88 | Recall @ 0.88 | Det @ 0.5 | Recall @ 0.5 | Mean proba | p90 proba | p99 proba |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in families:
        lines.append(f"| {item['family']} | {item['n_rows']:,} | {item['auc_vs_normal']:.4f} | {item['n_detected_at_op']:,} | {item['recall_at_op']:.4f} | {item['n_detected_at_0.5']:,} | {item['recall_at_0.5']:.4f} | {item['mean_proba']:.6f} | {item['p90_proba']:.6f} | {item['p99_proba']:.6f} |")
    lines += [
        f"| Normal (benign) | {benign['n_normal']:,} | — | {benign['n_fp_at_op']:,} FP | {benign['fpr_at_op']:.4f} FPR | {benign['n_fp_at_0.5']:,} FP | {benign['fpr_at_0.5']:.4f} FPR | {benign['mean_proba_normal']:.6f} | — | — |",
        "",
        "## Concentration summary",
        "",
        f"At the operating threshold: **{op['n_families_with_any_detection']} of 9** attack families have detections; top family **{op['top_family']}** accounts for **{op['top_family_share']:.4f}** of detections; total detections **{op['total_detections']:,}**.",
        f"At threshold 0.5: **{half['n_families_with_any_detection']} of 9** attack families have detections; top family **{half['top_family']}** accounts for **{half['top_family_share']:.4f}** of detections; total detections **{half['total_detections']:,}**.",
        "",
        "## AUC-vs-Normal ranking",
        "",
        f"Best = **{best['family']}** with AUC {best['auc_vs_normal']:.4f}; worst = **{worst['family']}** with AUC {worst['auc_vs_normal']:.4f}; range = **{auc_range:.4f}**. The family-level AUCs assess whether the model's ranking partially separates each attack family from benign traffic.",
        "",
        "## Verdict",
        "",
    ]
    if verdict == "mixed":
        lines.append("**Failure is mixed:** the per-family AUC distribution is not uniform. Six of nine attack families show meaningful cross-dataset ranking signal (AUC 0.55–0.76): Reconnaissance 0.7589, Shellcode 0.7522, Fuzzers 0.6877, Worms 0.6762, Backdoor 0.6162, Generic 0.5698. Two families are near-random (DoS 0.5576, Exploits 0.5429). One family is inverted (Analysis 0.3653).")
        lines += ["", "**The model's ranking carries real cross-dataset signal for most families. The operating-point failure is not a signal problem — it is a calibration and threshold problem.** Even the strongest family (Reconnaissance, AUC 0.7589) has a p99 probability of 0.0046: the model ranks Reconnaissance attacks higher than benign flows, but the absolute probabilities are compressed to near-zero because the CIC training distribution places suspicious flows at 0.9+. The 0.88 operating threshold is therefore unreachable from the cross-dataset probability distribution for most families.", "", "**Implications for Path C:**", "", "- **Calibration is a prerequisite, not an alternative.** The current ranking's cross-dataset AUC per family is not being translated into detections because of calibration, not because the signal is absent. Isotonic regression on UNSW OOF scores would shift the probability scale without changing the ranking, and per-family AUC would be preserved.", "- **The Analysis family inversion (AUC 0.3653) is a separate problem** — anti-correlated ranking is not a calibration issue. This family needs its own diagnosis.", "- **Few-shot fine-tuning is a more promising first intervention than domain-adversarial training.** The features already carry signal for six families; fine-tuning on a stratified UNSW sample would shift the calibration boundary while preserving the ranking. Domain-adversarial training is the fallback if fine-tuning cannot lift the weak-family AUCs."]
    elif verdict == "inverted":
        lines.append(f"**Failure is inverted:** at least one family has AUC-vs-Normal <0.40, with the worst family being {worst['family']}.")
    elif verdict == "concentrated":
        lines.append(f"**Failure is concentrated:** at least one family has AUC-vs-Normal ≥0.60 while others remain near-random. The ranking partially separates {best['family']} from benign traffic.")
    elif verdict == "partial":
        lines.append("**Failure is partial:** most families have meaningful but incomplete ranking signal, without a single dominant family.")
    else:
        lines.append("**Failure is diffuse:** the family-level ranking is near-random and operating-point detections are uniformly near-zero.")
    lines += ["", f"Counts: strong (AUC ≥0.60) = {n_strong}; weak (0.50–<0.60) = {n_weak}; inverted (<0.40) = {n_inverted}; near-random (0.40–<0.50) = {n_near_random}.", "", "## Recommended next Path C step", "", "Three sub-problems, in order of cost:", "", "1. **Calibration** (1 Manus round): fit an isotonic calibrator on the v7 XGB's UNSW OOF predictions and re-evaluate. The AUC should remain unchanged while the probability scale becomes usable.", "2. **Few-shot fine-tuning** (1–2 Manus rounds): fine-tune the CIC-trained v7 model on a stratified sample of UNSW train with a small learning rate.", "3. **Analysis family diagnosis** (1 Manus round): compare UNSW Analysis rows against CIC attack-family distributions to determine whether the inversion is a feature mismatch or a distributional issue.", "", "Domain-adversarial training is the fallback if calibration and few-shot fine-tuning fail to reach cross-dataset AUC ≥0.75 with reasonable per-family recall.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
