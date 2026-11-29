"""Prepare the notebook-aligned CIC/UNSW SOC evaluation datasets."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfFileSystem
from sklearn.model_selection import train_test_split

SEED = 42
CIC_DATASET_ID = "bvsam/cic-ids-2017"
UNSW_DATASET_ID = "lacg030175/UNSW-NB15"
UNSW_CONFIG = "temporal"
CIC_SAMPLE_LIMIT = 100_000
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
LABEL = "label"
CIC_COLUMNS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Label",
]

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


def _col_key(value: object) -> str:
    """Normalize a column name for alias matching."""
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _get_col(frame: pd.DataFrame, aliases: list[str], source: str) -> pd.Series:
    """Return the first matching column from a frame."""
    lookup = {_col_key(col): col for col in frame.columns}
    for alias in aliases:
        if _col_key(alias) in lookup:
            return frame[lookup[_col_key(alias)]]
    raise KeyError(f"Could not find any of {aliases} in {source}; columns={list(frame.columns)}")


def _numeric(series: pd.Series) -> pd.Series:
    """Convert a series to numeric values, coercing invalid values to NaN."""
    return pd.to_numeric(series, errors="coerce")


def _label_value(value: object) -> int:
    """Map benign/normal values to zero and every other value to one."""
    text = str(value).strip().lower()
    return 0 if text in {"benign", "normal", "0", "false", "negative", ""} else 1


def harmonize_cic(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's CIC-IDS2017 seven-feature mapping."""
    raw_label = _get_col(frame, ["Label", "attack_label", "class"], "CIC-IDS2017").astype("string").str.strip()
    valid = raw_label.notna() & raw_label.ne("")
    frame = frame.loc[valid].copy()
    raw_label = raw_label.loc[valid].astype(str).str.strip()
    out = pd.DataFrame(index=frame.index)
    out[FEATURES[0]] = _numeric(_get_col(frame, ["Flow Duration"], "CIC-IDS2017")) / 1_000_000
    out[FEATURES[1]] = _numeric(_get_col(frame, ["Total Fwd Packets"], "CIC-IDS2017"))
    out[FEATURES[2]] = _numeric(_get_col(frame, ["Total Backward Packets"], "CIC-IDS2017"))
    out[FEATURES[3]] = _numeric(_get_col(frame, ["Total Length of Fwd Packets"], "CIC-IDS2017"))
    out[FEATURES[4]] = _numeric(_get_col(frame, ["Total Length of Bwd Packets"], "CIC-IDS2017"))
    out[FEATURES[5]] = _numeric(_get_col(frame, ["Fwd Packet Length Mean"], "CIC-IDS2017"))
    out[FEATURES[6]] = _numeric(_get_col(frame, ["Bwd Packet Length Mean"], "CIC-IDS2017"))
    out[LABEL] = raw_label.map(_label_value).astype("int8").to_numpy()
    out["dataset_source"] = "CIC-IDS2017"
    out["raw_label"] = raw_label.to_numpy()
    return out.reset_index(drop=True)


def harmonize_unsw(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's UNSW-NB15 seven-feature mapping and binary label."""
    raw_binary = _numeric(_get_col(frame, ["label"], "UNSW-NB15"))
    valid = raw_binary.isin([0, 1])
    frame = frame.loc[valid].copy()
    raw_binary = raw_binary.loc[valid].astype("int8")
    raw_category = _get_col(frame, ["attack_cat", "attack category"], "UNSW-NB15").astype("string").str.strip()
    out = pd.DataFrame(index=frame.index)
    out[FEATURES[0]] = _numeric(_get_col(frame, ["dur"], "UNSW-NB15"))
    out[FEATURES[1]] = _numeric(_get_col(frame, ["spkts"], "UNSW-NB15"))
    out[FEATURES[2]] = _numeric(_get_col(frame, ["dpkts"], "UNSW-NB15"))
    out[FEATURES[3]] = _numeric(_get_col(frame, ["sbytes"], "UNSW-NB15"))
    out[FEATURES[4]] = _numeric(_get_col(frame, ["dbytes"], "UNSW-NB15"))
    out[FEATURES[5]] = _numeric(_get_col(frame, ["smean", "smeansz"], "UNSW-NB15"))
    out[FEATURES[6]] = _numeric(_get_col(frame, ["dmean", "dmeansz"], "UNSW-NB15"))
    out[LABEL] = raw_binary.to_numpy()
    out["dataset_source"] = "UNSW-NB15"
    out["raw_label"] = raw_category.fillna("").astype(str).to_numpy()
    return out.reset_index(drop=True)


def _timestamp_or_order_columns(columns: list[object]) -> list[str]:
    """Find explicit timestamp/date/order columns without treating generic IDs as time."""
    names = [str(c) for c in columns]
    candidates = []
    for name in names:
        key = _col_key(name)
        if any(token in key for token in ("timestamp", "datetime", "date", "capturetime", "eventtime", "flowtime", "order")):
            candidates.append(name)
    return candidates


def load_and_cache_raw() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load the notebook's datasets and cache raw source files under data/raw."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    cic_files = sorted(fs.glob(f"datasets/{CIC_DATASET_ID}/machine_learning/*.parquet"))
    cic_parts = []
    for path in cic_files:
        part = pd.read_parquet(f"hf://{path}", columns=CIC_COLUMNS)
        part["source_file"] = Path(path).name
        cic_parts.append(part)
    cic_full = pd.concat(cic_parts, ignore_index=True)
    cic_raw = cic_full.sample(n=min(CIC_SAMPLE_LIMIT, len(cic_full)), random_state=SEED).reset_index(drop=True)
    cic_raw.to_parquet(RAW_DIR / "cic_ids2017_sample.parquet", index=False)

    unsw = load_dataset(UNSW_DATASET_ID, UNSW_CONFIG)
    unsw_train = unsw["train"].to_pandas()
    unsw_test = unsw["test"].to_pandas()
    unsw_train.to_parquet(RAW_DIR / "unsw_nb15_temporal_train.parquet", index=False)
    unsw_test.to_parquet(RAW_DIR / "unsw_nb15_temporal_test.parquet", index=False)
    unsw_raw = pd.concat([unsw_train, unsw_test], ignore_index=True)

    source_columns = {
        "CIC-IDS2017": [str(c) for c in cic_raw.columns],
        "UNSW-NB15": [str(c) for c in unsw_raw.columns],
    }
    order_columns = {
        source: _timestamp_or_order_columns(cols) for source, cols in source_columns.items()
    }
    metadata = {
        "cic_dataset_id": CIC_DATASET_ID,
        "unsw_dataset_id": UNSW_DATASET_ID,
        "unsw_config": UNSW_CONFIG,
        "cic_sample_limit": CIC_SAMPLE_LIMIT,
        "cic_source_files": len(cic_files),
        "raw_rows": {"CIC-IDS2017": int(len(cic_raw)), "UNSW-NB15": int(len(unsw_raw))},
        "raw_columns": source_columns,
        "timestamp_or_order_columns_detected": order_columns,
    }
    return cic_raw, unsw_raw, metadata


def main() -> None:
    """Prepare train, in-domain test, cross-dataset test, labels, and split manifest."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cic_raw, unsw_raw, metadata = load_and_cache_raw()
    cic = harmonize_cic(cic_raw)
    unsw = harmonize_unsw(unsw_raw)

    labels_seen = {
        "CIC-IDS2017": {
            "source_label_column": "Label",
            "vocabulary": sorted(cic["raw_label"].astype(str).unique().tolist()),
        },
        "UNSW-NB15": {
            "source_label_columns": ["label", "attack_cat"],
            "binary_label_vocabulary": sorted(unsw[LABEL].astype(int).unique().tolist()),
            "attack_category_vocabulary": sorted(unsw["raw_label"].astype(str).unique().tolist()),
        },
    }
    (REPORTS_DIR / "labels_seen.json").write_text(json.dumps(labels_seen, indent=2), encoding="utf-8")

    combined = pd.concat([cic, unsw], ignore_index=True)
    before_dedup = len(combined)
    duplicate_key = FEATURES + [LABEL]
    combined = combined.drop_duplicates(subset=duplicate_key, keep="first").reset_index(drop=True)
    dedup_removed = before_dedup - len(combined)
    cic_dedup = combined.loc[combined["dataset_source"].eq("CIC-IDS2017")].copy()
    unsw_dedup = combined.loc[combined["dataset_source"].eq("UNSW-NB15")].copy()

    # No explicit timestamp/order column was exposed by the audited notebook schema.
    # Use the requested deterministic stratified fallback on the CIC in-domain sample.
    train, test = train_test_split(
        cic_dedup,
        test_size=0.20,
        stratify=cic_dedup[LABEL],
        random_state=SEED,
    )
    output_columns = FEATURES + [LABEL]
    train[output_columns].to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test[output_columns].to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    unsw_dedup[output_columns].to_parquet(PROCESSED_DIR / "test_cross.parquet", index=False)

    manifest = {
        "datasets": {"CIC-IDS2017": CIC_DATASET_ID, "UNSW-NB15": UNSW_DATASET_ID},
        "unsw_config": UNSW_CONFIG,
        "features": FEATURES,
        "label": LABEL,
        "label_rule": "benign/normal -> 0; everything else -> 1",
        "deduplication": {
            "key": duplicate_key,
            "scope": "combined harmonized CIC + UNSW data before splitting",
            "rows_before": int(before_dedup),
            "rows_after": int(len(combined)),
            "exact_duplicates_removed": int(dedup_removed),
        },
        "split": {
            "strategy": "stratified, not temporal",
            "seed": SEED,
            "in_domain_dataset": "CIC-IDS2017",
            "cross_dataset": "UNSW-NB15",
            "test_size": 0.20,
            "limitation": "The audited notebook exposes no explicit timestamp/order column. UNSW is loaded with the temporal configuration, but its partitioning rule is not reconstructible from a visible field; UNSW is therefore retained as test_cross rather than used to claim a reconstructed temporal split.",
        },
        "row_counts": {
            "train": int(len(train)),
            "test": int(len(test)),
            "test_cross": int(len(unsw_dedup)),
            "train_attack": int(train[LABEL].sum()),
            "test_attack": int(test[LABEL].sum()),
            "test_cross_attack": int(unsw_dedup[LABEL].sum()),
        },
        "raw_cache": metadata,
    }
    (PROCESSED_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
