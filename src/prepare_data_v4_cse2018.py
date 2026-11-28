"""Build the sampled CSE-CIC-IDS2018 v4 transfer split with runtime schema discovery."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from prepare_data import FEATURES, LABEL, SEED
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, SEED

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "data" / "raw" / "cse_cic_ids2018" / "_downloads"
CACHE_DIR = ROOT / "data" / "raw" / "cse_cic_ids2018"
OUT_DIR = ROOT / "data" / "processed" / "v4_cse2018"
REPORTS_DIR = ROOT / "reports"
SAMPLE_ROWS_PER_FILE = 200_000
MIN_CACHED_ROWS = 800_000

ALIASES = {
    "flow_duration_seconds": ["Flow Duration", "Flow_Duration", "flow duration"],
    "src_packets": ["Total Fwd Packets", "Tot Fwd Pkts", "Tot Fwd Packets", "Total Fwd Pkts"],
    "dst_packets": ["Total Backward Packets", "Tot Bwd Pkts", "Tot Bwd Packets", "Total Bwd Pkts"],
    "src_bytes": ["Total Length of Fwd Packets", "TotLen Fwd Pkts", "TotLen Fwd Packets", "Total Len Fwd Pkts"],
    "dst_bytes": ["Total Length of Bwd Packets", "TotLen Bwd Pkts", "TotLen Bwd Packets", "Total Len Bwd Pkts"],
    "src_mean_packet_bytes": ["Fwd Packet Length Mean", "Fwd Pkt Len Mean", "Fwd Packet Len Mean"],
    "dst_mean_packet_bytes": ["Bwd Packet Length Mean", "Bwd Pkt Len Mean", "Bwd Packet Len Mean"],
    "raw_label": ["Label", "label", "Class", "class"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def resolve_alias(columns: list[str], target: str, source: str) -> tuple[str, list[str]]:
    lookup = {normalize(column): column for column in columns}
    candidates = []
    for alias in ALIASES[target]:
        candidates.append(alias)
        if normalize(alias) in lookup:
            return lookup[normalize(alias)], candidates
    raise KeyError(f"No confident alias for {target!r} in {source}; columns={columns}")


def load_sample(path: Path, cache_path: Path) -> tuple[pd.DataFrame, dict]:
    header = pd.read_csv(path, nrows=0)
    columns = [str(column) for column in header.columns]
    resolved = {}
    tried = {}
    for target in ALIASES:
        resolved[target], tried[target] = resolve_alias(columns, target, path.name)
    raw = pd.read_csv(path, nrows=SAMPLE_ROWS_PER_FILE, low_memory=False)
    raw.columns = [str(column) for column in raw.columns]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache_path, index=False)
    raw_label_column = resolved["raw_label"]
    raw_labels = raw[raw_label_column].astype(str).str.strip()
    header_rows = raw_labels.eq("Label")
    raw = raw.loc[~header_rows].copy()
    raw_labels = raw_labels.loc[~header_rows]
    output = pd.DataFrame(index=raw.index)
    for feature in FEATURES:
        column = resolved[feature]
        output[feature] = pd.to_numeric(raw[column], errors="coerce")
    duration_raw = output["flow_duration_seconds"].dropna()
    raw_duration_median = float(duration_raw.median()) if len(duration_raw) else None
    # CICFlowMeter duration is in microseconds; verify the transformed scale is plausible.
    output["flow_duration_seconds"] = output["flow_duration_seconds"] / 1_000_000.0
    converted_duration_median = float(output["flow_duration_seconds"].dropna().median()) if output["flow_duration_seconds"].notna().any() else None
    output[LABEL] = raw_labels.map(lambda value: 0 if value.strip().lower() == "benign" else 1).astype("int8")
    output["raw_label"] = raw_labels.to_numpy()
    output["source_file"] = path.name
    output = output.replace([np.inf, -np.inf], np.nan)
    return output.reset_index(drop=True), {
        "source_file": path.name,
        "download_path": str(path.relative_to(ROOT)),
        "cache_path": str(cache_path.relative_to(ROOT)),
        "header_columns": columns,
        "resolved_aliases": resolved,
        "alias_candidates_checked": tried,
        "raw_rows_read": int(len(raw) + int(header_rows.sum())),
        "header_rows_removed": int(header_rows.sum()),
        "rows_after_header_cleanup": int(len(raw)),
        "raw_duration_median": raw_duration_median,
        "duration_unit_conversion": "microseconds_to_seconds_divide_by_1e6",
        "converted_duration_median_seconds": converted_duration_median,
        "raw_label_vocabulary": raw_labels.value_counts(dropna=False).to_dict(),
        "download_sha256": sha256(path),
        "cache_sha256": sha256(cache_path),
    }


def main() -> None:
    if not DOWNLOAD_DIR.exists():
        raise FileNotFoundError(f"CSE-2018 download directory missing: {DOWNLOAD_DIR}")
    paths = sorted(DOWNLOAD_DIR.glob("*.csv"))
    if not paths:
        raise FileNotFoundError("No CSE-2018 CSV files found in the download directory")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    file_audits = []
    for path in paths:
        cache_path = CACHE_DIR / f"{path.stem}_sample{SAMPLE_ROWS_PER_FILE}.csv"
        frame, audit = load_sample(path, cache_path)
        frames.append(frame)
        file_audits.append(audit)
    combined = pd.concat(frames, ignore_index=True)
    rows_before_dedup = len(combined)
    if rows_before_dedup < MIN_CACHED_ROWS:
        raise RuntimeError(f"cached rows {rows_before_dedup} below stop threshold {MIN_CACHED_ROWS}")
    if combined[FEATURES + [LABEL]].isna().any().any():
        nan_counts = combined[FEATURES + [LABEL]].isna().sum().to_dict()
        raise AssertionError(f"NaN in required harmonized columns: {nan_counts}")
    dedup_key = FEATURES + [LABEL]
    deduped = combined.drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)
    rows_removed = rows_before_dedup - len(deduped)
    train, test = train_test_split(deduped, test_size=0.20, stratify=deduped[LABEL], random_state=SEED)
    output_columns = FEATURES + [LABEL, "raw_label", "source_file"]
    train[output_columns].reset_index(drop=True).to_parquet(OUT_DIR / "train.parquet", index=False)
    test[output_columns].reset_index(drop=True).to_parquet(OUT_DIR / "test.parquet", index=False)
    all_labels = combined["raw_label"].astype(str).value_counts().sort_index().to_dict()
    alias_map = {
        "experiment": "v4 CSE-CIC-IDS2018 runtime schema harmonization",
        "source": "official CSE-CIC-IDS2018 Processed Traffic Data for ML Algorithms",
        "sample_rows_per_file": SAMPLE_ROWS_PER_FILE,
        "files": file_audits,
        "features": FEATURES,
        "label_rule": "Benign/BENIGN -> 0; everything else -> 1; repeated header rows with Label are removed",
        "raw_label_vocabulary_counts": all_labels,
        "duration_unit_decision": "Flow Duration is treated as microseconds and divided by 1e6; each file audit records raw and converted medians.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    alias_path = REPORTS_DIR / "v4_cse2018_alias_map.json"
    alias_path.write_text(json.dumps(alias_map, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment": "v4 CSE-CIC-IDS2018 direct transfer",
        "source": "official CSE-CIC-IDS2018 processed CSV prefixes",
        "source_files": [{"path": item["cache_path"], "sha256": item["cache_sha256"], "rows": item["rows_after_header_cleanup"]} for item in file_audits],
        "alias_map_path": str(alias_path.relative_to(ROOT)),
        "alias_map_sha256": sha256(alias_path),
        "features": FEATURES,
        "output_columns": output_columns,
        "label_rule": "Benign/BENIGN -> 0; everything else -> 1",
        "split": {"strategy": "stratified", "test_size": 0.20, "seed": SEED},
        "deduplication": {"key": dedup_key, "rows_before": int(rows_before_dedup), "rows_after": int(len(deduped)), "exact_duplicates_removed": int(rows_removed)},
        "row_counts": {"train": int(len(train)), "test": int(len(test)), "attack_train": int(train[LABEL].sum()), "attack_test": int(test[LABEL].sum())},
        "label_distribution": {"all": combined[LABEL].value_counts().sort_index().to_dict(), "train": train[LABEL].value_counts().sort_index().to_dict(), "test": test[LABEL].value_counts().sort_index().to_dict(), "raw_vocabulary": all_labels},
        "note": "CIC-IDS2017 test.parquet remains the primary cross-dataset target; CSE-2018 is a second target, not a replacement.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (OUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"alias_map": str(alias_path), "split_manifest": str(OUT_DIR / 'split_manifest.json'), "rows_before_dedup": rows_before_dedup, "rows_after_dedup": len(deduped), "rows_removed": rows_removed, "row_counts": manifest["row_counts"], "raw_label_vocabulary": all_labels}, indent=2))


if __name__ == "__main__":
    main()
