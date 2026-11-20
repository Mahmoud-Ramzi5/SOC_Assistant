"""Diagnose train/test leakage under 7-feature versus 10-feature deduplication."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfFileSystem
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "leakage_check_v2b.json"
SEED = 42
FEATURES = [
    "flow_duration_seconds", "src_packets", "dst_packets", "src_bytes",
    "dst_bytes", "src_mean_packet_bytes", "dst_mean_packet_bytes",
    "flow_bytes_per_second", "flow_packets_per_second", "packet_length_mean",
]
BASE_FEATURES = FEATURES[:7]
LABEL = "label"
CIC_COLUMNS = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Flow Bytes/s",
    "Flow Packets/s", "Packet Length Mean", "Label",
]


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _get(frame: pd.DataFrame, name: str) -> pd.Series:
    lookup = {_key(c): c for c in frame.columns}
    return frame[lookup[_key(name)]]


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _label(value: object) -> int:
    return 0 if str(value).strip().lower() in {"benign", "normal", "0", "false", "negative", ""} else 1


def load_harmonized() -> tuple[pd.DataFrame, dict]:
    fs = HfFileSystem()
    paths = sorted(fs.glob("datasets/bvsam/cic-ids-2017/machine_learning/*.parquet"))
    cic_parts = []
    for path in paths:
        part = pd.read_parquet(f"hf://{path}", columns=CIC_COLUMNS)
        cic_parts.append(part)
    cic_raw = pd.concat(cic_parts, ignore_index=True).sample(n=100_000, random_state=SEED).reset_index(drop=True)
    unsw_paths = [RAW_DIR / "unsw_nb15_temporal_train.parquet", RAW_DIR / "unsw_nb15_temporal_test.parquet"]
    unsw_raw = pd.concat([pd.read_parquet(path) for path in unsw_paths], ignore_index=True)

    cic = pd.DataFrame(index=cic_raw.index)
    cic["flow_duration_seconds"] = _num(_get(cic_raw, "Flow Duration")) / 1_000_000
    cic["src_packets"] = _num(_get(cic_raw, "Total Fwd Packets"))
    cic["dst_packets"] = _num(_get(cic_raw, "Total Backward Packets"))
    cic["src_bytes"] = _num(_get(cic_raw, "Total Length of Fwd Packets"))
    cic["dst_bytes"] = _num(_get(cic_raw, "Total Length of Bwd Packets"))
    cic["src_mean_packet_bytes"] = _num(_get(cic_raw, "Fwd Packet Length Mean"))
    cic["dst_mean_packet_bytes"] = _num(_get(cic_raw, "Bwd Packet Length Mean"))
    cic["flow_bytes_per_second"] = _num(_get(cic_raw, "Flow Bytes/s"))
    cic["flow_packets_per_second"] = _num(_get(cic_raw, "Flow Packets/s"))
    cic["packet_length_mean"] = _num(_get(cic_raw, "Packet Length Mean"))
    cic[LABEL] = _get(cic_raw, "Label").map(_label).astype("int8")
    cic["dataset_source"] = "CIC-IDS2017"

    valid = _num(_get(unsw_raw, "label")).isin([0, 1])
    unsw_raw = unsw_raw.loc[valid].copy()
    dur = _num(_get(unsw_raw, "dur"))
    spkts = _num(_get(unsw_raw, "Spkts"))
    dpkts = _num(_get(unsw_raw, "Dpkts"))
    packet_total = spkts + dpkts
    unsw = pd.DataFrame(index=unsw_raw.index)
    unsw["flow_duration_seconds"] = dur
    unsw["src_packets"] = spkts
    unsw["dst_packets"] = dpkts
    unsw["src_bytes"] = _num(_get(unsw_raw, "sbytes"))
    unsw["dst_bytes"] = _num(_get(unsw_raw, "dbytes"))
    unsw["src_mean_packet_bytes"] = _num(_get(unsw_raw, "smeansz"))
    unsw["dst_mean_packet_bytes"] = _num(_get(unsw_raw, "dmeansz"))
    unsw["flow_bytes_per_second"] = _num(_get(unsw_raw, "rate"))
    unsw["flow_packets_per_second"] = packet_total / dur.replace(0, np.nan)
    unsw["packet_length_mean"] = (unsw["src_bytes"] + unsw["dst_bytes"]) / packet_total.replace(0, np.nan)
    unsw[LABEL] = _num(_get(unsw_raw, "label")).astype("int8")
    unsw["dataset_source"] = "UNSW-NB15"

    combined = pd.concat([cic, unsw], ignore_index=True)
    return combined, {
        "cic_source_files": len(paths),
        "cic_sample_rows": len(cic),
        "unsw_source_rows": len(unsw),
        "combined_rows": len(combined),
        "unsw_dur_median_seconds": float(dur.quantile(0.5)),
        "cic_flow_bytes_inf": int(np.isinf(cic["flow_bytes_per_second"]).sum()),
        "cic_flow_bytes_nan": int(cic["flow_bytes_per_second"].isna().sum()),
    }


def split_and_overlap(frame: pd.DataFrame, dedup_key: list[str]) -> tuple[int, int, int]:
    deduped = frame.drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)
    cic = deduped[deduped["dataset_source"].eq("CIC-IDS2017")]
    train, test = train_test_split(cic, test_size=0.20, stratify=cic[LABEL], random_state=SEED)
    train_keys = set(map(tuple, train[BASE_FEATURES + [LABEL]].to_numpy()))
    test_keys = set(map(tuple, test[BASE_FEATURES + [LABEL]].to_numpy()))
    return len(deduped), len(train_keys & test_keys), len(train) + len(test)


def main() -> None:
    combined, meta = load_harmonized()
    key7 = BASE_FEATURES + [LABEL]
    key10 = FEATURES + [LABEL]
    rows_7, overlap_7, cic_rows_7 = split_and_overlap(combined, key7)
    rows_10, overlap_10, cic_rows_10 = split_and_overlap(combined, key10)
    result = {
        "methodology": {
            "sample_seed": SEED,
            "dedup_key_7": key7,
            "dedup_key_10": key10,
            "split": "train_test_split(stratify=label, test_size=0.20, random_state=42)",
        },
        "raw_and_dedup_rows": {
            **meta,
            "rows_after_7_feature_dedup": rows_7,
            "rows_after_10_feature_dedup": rows_10,
            "additional_rows_retained_by_10_feature_dedup": rows_10 - rows_7,
            "cic_rows_after_7_feature_dedup": cic_rows_7,
            "cic_rows_after_10_feature_dedup": cic_rows_10,
        },
        "leakage_metric_unique_7_feature_label_tuples_in_both_halves": {
            "seven_feature_dedup_path": overlap_7,
            "ten_feature_dedup_path": overlap_10,
        },
    }
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
