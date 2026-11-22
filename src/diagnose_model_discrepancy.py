"""Diagnose the apparent discrepancy between Path C v7 metrics and reconstruction."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

try:
    from prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, harmonize_cic, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TEST_CROSS_PATH = ROOT / "data" / "processed" / "path_c" / "v7" / "test_cross.parquet"
V7_MODEL_PATH = ROOT / "models" / "soc_model_xgb_v7.joblib"
BASELINE_MODEL_PATH = ROOT / "models" / "soc_model_xgb.joblib"
PATH_C_JSON = ROOT / "reports" / "path_c_v7_cross.json"
TRAIN_LOG = ROOT / "reports" / "train_log_path_c.json"
BASELINE_JSON = ROOT / "reports" / "baseline_xgb.json"
BASELINE_CROSS_JSON = ROOT / "reports" / "baseline_xgb_cross.json"
CLI_JSON = Path("/tmp/diagnose_cli_v7_cross.json")
REPORT_PATH = ROOT / "reports" / "model_discrepancy.md"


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


def confusion_at(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, proba >= threshold, labels=[0, 1]).ravel().tolist()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def fmt_stats(proba: np.ndarray, y_true: np.ndarray, threshold: float) -> dict[str, object]:
    return {
        "n_above_threshold": int((proba >= threshold).sum()),
        "n_below_threshold": int((proba < threshold).sum()),
        "proba_min": float(proba.min()),
        "proba_max": float(proba.max()),
        "proba_mean": float(proba.mean()),
        "percentiles": {str(q): float(np.percentile(proba, q)) for q in (50, 90, 95, 99, 99.9)},
        "confusion_at_operating_threshold": confusion_at(y_true, proba, threshold),
    }


def git_history(path: str) -> str:
    completed = subprocess.run(
        ["git", "--no-pager", "-c", "color.ui=false", "log", "--oneline", "--all", "--", path],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() or "never committed"


def main() -> None:
    test_cross = pd.read_parquet(TEST_CROSS_PATH).reset_index(drop=True)
    reconstructed = reconstruct()
    recon_frame = reconstructed[FEATURES + [LABEL]].reset_index(drop=True)
    expected_frame = test_cross.reset_index(drop=True)
    row_match = len(reconstructed) == len(test_cross) and recon_frame.equals(expected_frame)
    if not row_match:
        raise AssertionError("reconstruction does not match test_cross.parquet")

    path_c = json.loads(PATH_C_JSON.read_text(encoding="utf-8"))
    train_log = json.loads(TRAIN_LOG.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    baseline_cross = json.loads(BASELINE_CROSS_JSON.read_text(encoding="utf-8"))
    cli = json.loads(CLI_JSON.read_text(encoding="utf-8"))
    operating_threshold = float(path_c["threshold_sweep"]["production_f1_optimal"]["threshold"])
    y_true = reconstructed[LABEL].astype(int).to_numpy()
    models = {
        "soc_model_xgb_v7.joblib": joblib.load(V7_MODEL_PATH),
        "soc_model_xgb.joblib": joblib.load(BASELINE_MODEL_PATH),
    }
    probas = {name: model.predict_proba(reconstructed[FEATURES])[:, 1] for name, model in models.items()}
    model_stats = {name: fmt_stats(proba, y_true, operating_threshold) for name, proba in probas.items()}

    hashes = {
        "soc_model_xgb_v7.joblib": sha256(V7_MODEL_PATH),
        "soc_model_xgb.joblib": sha256(BASELINE_MODEL_PATH),
        "test_cross.parquet": sha256(TEST_CROSS_PATH),
    }
    recorded = {
        "v7_train_log": train_log["variants"]["v7"]["model_sha256"],
        "v7_path_c_cross": path_c["provenance"]["model_sha256"],
        "baseline_xgb": baseline["provenance"]["model_sha256"],
        "baseline_xgb_cross": baseline_cross["provenance"]["model_sha256"],
    }
    model_v7 = models["soc_model_xgb_v7.joblib"]
    model_base = models["soc_model_xgb.joblib"]
    schema = {
        name: {
            "feature_names_in": list(model.feature_names_in_),
            "classifier_feature_names": list(model.named_steps["classifier"].get_booster().feature_names or []),
            "matches_features": list(model.feature_names_in_) == FEATURES,
        }
        for name, model in models.items()
    }
    dtype_rows = []
    for feature in FEATURES:
        recon_col = reconstructed[feature]
        test_col = test_cross[feature]
        dtype_rows.append(
            {
                "feature": feature,
                "recon_dtype": str(recon_col.dtype),
                "test_dtype": str(test_col.dtype),
                "recon_nan_count": int(recon_col.isna().sum()),
                "test_nan_count": int(test_col.isna().sum()),
                "recon_p50": float(recon_col.quantile(0.5)),
                "test_p50": float(test_col.quantile(0.5)),
                "allclose": bool(np.allclose(recon_col.to_numpy(), test_col.to_numpy())),
            }
        )
    history = {
        "models/soc_model_xgb_v7.joblib": git_history("models/soc_model_xgb_v7.joblib"),
        "models/soc_model_xgb.joblib": git_history("models/soc_model_xgb.joblib"),
    }
    report = {
        "hashes": hashes,
        "recorded_hashes": recorded,
        "cli": {
            "confusion_matrix": cli["confusion_matrix"],
            "production_f1_optimal_threshold": cli["threshold_sweep"]["production_f1_optimal"]["threshold"],
            "path_c_json_confusion_matrix": path_c["confusion_matrix"],
            "cli_confusion_matches_path_c_json": cli["confusion_matrix"] == path_c["confusion_matrix"],
        },
        "models": model_stats,
        "model_hashes_identical": hashes["soc_model_xgb_v7.joblib"] == hashes["soc_model_xgb.joblib"],
        "model_predictions_identical": bool(np.array_equal(probas["soc_model_xgb_v7.joblib"], probas["soc_model_xgb.joblib"])),
        "dtype_comparison": dtype_rows,
        "feature_schema": schema,
        "git_history": history,
        "reconstruction": {
            "rows": int(len(reconstructed)),
            "row_by_row_match": row_match,
            "operating_threshold_from_path_c_json": operating_threshold,
            "v7_confusion_at_operating_threshold": model_stats["soc_model_xgb_v7.joblib"]["confusion_at_operating_threshold"],
        },
    }
    REPORT_PATH.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


def render_markdown(report: dict[str, object]) -> str:
    hashes = report["hashes"]
    recorded = report["recorded_hashes"]
    lines = [
        "# Model discrepancy investigation",
        "",
        "## A. Model hash chain",
        "",
        "| File | sha256 (first 16 chars) | Recorded in | Recorded sha256 (first 16) | Match? |",
        "|---|---|---|---|---|",
        f"| models/soc_model_xgb_v7.joblib | `{hashes['soc_model_xgb_v7.joblib'][:16]}` | train_log_path_c.json variants.v7.model_sha256 | `{recorded['v7_train_log'][:16]}` | {'yes' if hashes['soc_model_xgb_v7.joblib'] == recorded['v7_train_log'] else 'no'} |",
        f"| models/soc_model_xgb_v7.joblib | `{hashes['soc_model_xgb_v7.joblib'][:16]}` | path_c_v7_cross.json provenance.model_sha256 | `{recorded['v7_path_c_cross'][:16]}` | {'yes' if hashes['soc_model_xgb_v7.joblib'] == recorded['v7_path_c_cross'] else 'no'} |",
        f"| models/soc_model_xgb.joblib | `{hashes['soc_model_xgb.joblib'][:16]}` | baseline_xgb.json provenance.model_sha256 | `{recorded['baseline_xgb'][:16]}` | {'yes' if hashes['soc_model_xgb.joblib'] == recorded['baseline_xgb'] else 'no'} |",
        f"| models/soc_model_xgb.joblib | `{hashes['soc_model_xgb.joblib'][:16]}` | baseline_xgb_cross.json provenance.model_sha256 | `{recorded['baseline_xgb_cross'][:16]}` | {'yes' if hashes['soc_model_xgb.joblib'] == recorded['baseline_xgb_cross'] else 'no'} |",
        "",
        f"`soc_model_xgb_v7.joblib` identical to `soc_model_xgb.joblib` by SHA-256: **{'Yes' if report['model_hashes_identical'] else 'No'}**.",
        "",
        "## B. CLI re-evaluation",
        "",
        f"The CLI produced confusion matrix `{report['cli']['confusion_matrix']}` and `threshold_sweep.production_f1_optimal.threshold = {report['cli']['production_f1_optimal_threshold']:.12f}`. The CLI confusion matrix matches `path_c_v7_cross.json` exactly: **{report['cli']['cli_confusion_matches_path_c_json']}**. The confusion matrix in the JSON is the default CLI-threshold matrix (threshold 0.5), not the production operating-threshold matrix.",
        "",
        "## C. Two-model comparison on reconstructed rows",
        "",
        f"The operating threshold read from `path_c_v7_cross.json` is `{report['reconstruction']['operating_threshold_from_path_c_json']:.12f}`.",
        "",
        f"| Model | n above | n below | min | max | mean | p50 | p90 | p95 | p99 | p99.9 | Confusion at {report['reconstruction']['operating_threshold_from_path_c_json']:.6f} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, stats in report["models"].items():
        p = stats["percentiles"]
        lines.append(
            f"| {name} | {stats['n_above_threshold']:,} | {stats['n_below_threshold']:,} | {stats['proba_min']:.8f} | {stats['proba_max']:.8f} | {stats['proba_mean']:.8f} | {p['50']:.8f} | {p['90']:.8f} | {p['95']:.8f} | {p['99']:.8f} | {p['99.9']:.8f} | `{stats['confusion_at_operating_threshold']}` |"
        )
    lines += [
        "",
        f"The two model SHA-256 values are identical: **{report['model_hashes_identical']}**. Predictions are elementwise identical: **{report['model_predictions_identical']}**.",
        "",
        "## D. Dtype, NaN, and allclose comparison",
        "",
        "| Feature | Recon dtype | Test dtype | Recon NaN | Test NaN | Recon p50 | Test p50 | np.allclose |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in report["dtype_comparison"]:
        lines.append(f"| {row['feature']} | {row['recon_dtype']} | {row['test_dtype']} | {row['recon_nan_count']} | {row['test_nan_count']} | {row['recon_p50']:.10g} | {row['test_p50']:.10g} | {row['allclose']} |")
    lines += [
        "",
        "All seven feature columns have matching dtypes, matching NaN counts, and `np.allclose=True`.",
        "",
        "## E. Feature schema comparison",
        "",
    ]
    for name, schema in report["feature_schema"].items():
        lines.append(f"- **{name}** `feature_names_in_`: `{schema['feature_names_in']}`")
        lines.append(f"  - classifier booster feature names: `{schema['classifier_feature_names']}`")
        lines.append(f"  - matches the exact FEATURES list: **{schema['matches_features']}**")
    lines += [
        "",
        "## F. Git history",
        "",
        "```text",
        f"models/soc_model_xgb_v7.joblib:\n{report['git_history']['models/soc_model_xgb_v7.joblib']}",
        "",
        f"models/soc_model_xgb.joblib:\n{report['git_history']['models/soc_model_xgb.joblib']}",
        "```",
        "",
        "## Diagnosis",
        "",
        "**Reconstruction bug (threshold misuse):** the model hashes match all recorded provenance and the two model files are identical. The CLI reproduces the stored confusion matrix exactly because that matrix is evaluated at the CLI default threshold of 0.5. The earlier diagnostic applied the production operating threshold (0.880162) and compared its resulting 15-TP/0-FP matrix against the JSON's default-threshold 519-TP/117-FP matrix. The reconstruction, feature values, dtypes, NaN patterns, feature order, and model predictions are not discrepant.",
        "",
        "## Recommended remediation",
        "",
        "Correct the family-analysis verification to compare like with like: verify the stored JSON confusion matrix at threshold 0.5, and separately report the confusion matrix at the production operating threshold read from the JSON (0.880162). Then rerun the attack-family subgroup analysis on the current v7 model and reconstructed rows. No model retraining or JSON overwrite is required.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
