"""Prepare shared-split feature ablations for the first Path C experiment."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from prepare_data import FEATURES as V7_FEATURES
    from prepare_data import LABEL, SEED, harmonize_cic, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES as V7_FEATURES
    from src.prepare_data import LABEL, SEED, harmonize_cic, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed" / "path_c"

VARIANTS = {
    "v4": ["src_packets", "dst_packets", "src_bytes", "dst_bytes"],
    "v5a": ["src_packets", "dst_packets", "src_bytes", "dst_bytes", "src_mean_packet_bytes"],
    "v5b": ["src_packets", "dst_packets", "src_bytes", "dst_bytes", "dst_mean_packet_bytes"],
    "v7": V7_FEATURES.copy(),
}


def load_cached_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load exactly the cached source sample and UNSW temporal partitions used by v1."""
    cic_path = RAW_DIR / "cic_ids2017_sample.parquet"
    unsw_train_path = RAW_DIR / "unsw_nb15_temporal_train.parquet"
    unsw_test_path = RAW_DIR / "unsw_nb15_temporal_test.parquet"
    paths = [cic_path, unsw_train_path, unsw_test_path]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Path C requires the v1 raw cache; missing: {missing}")
    cic_raw = pd.read_parquet(cic_path)
    unsw_raw = pd.concat(
        [pd.read_parquet(unsw_train_path), pd.read_parquet(unsw_test_path)],
        ignore_index=True,
    )
    return cic_raw, unsw_raw


def main() -> None:
    cic_raw, unsw_raw = load_cached_sources()
    cic = harmonize_cic(cic_raw)
    unsw = harmonize_unsw(unsw_raw)
    combined = pd.concat([cic, unsw], ignore_index=True)

    dedup_key = V7_FEATURES + [LABEL]
    shared = combined.drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)
    cic_shared = shared.loc[shared["dataset_source"].eq("CIC-IDS2017")].copy()
    unsw_shared = shared.loc[shared["dataset_source"].eq("UNSW-NB15")].copy()
    train_shared, test_shared = train_test_split(
        cic_shared,
        test_size=0.20,
        stratify=cic_shared[LABEL],
        random_state=SEED,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, dict[str, int]] = {}
    for variant, features in VARIANTS.items():
        variant_dir = OUTPUT_DIR / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        output_columns = features + [LABEL]
        frames = {
            "train": train_shared[output_columns],
            "test": test_shared[output_columns],
            "test_cross": unsw_shared[output_columns],
        }
        for split, frame in frames.items():
            frame.to_parquet(variant_dir / f"{split}.parquet", index=False)
        row_counts[variant] = {split: int(len(frame)) for split, frame in frames.items()}

    expected_counts = {"train": len(train_shared), "test": len(test_shared), "test_cross": len(unsw_shared)}
    if any(counts != expected_counts for counts in row_counts.values()):
        raise AssertionError(f"variant row counts differ: {row_counts}; expected={expected_counts}")

    manifest = {
        "experiment": "Path C feature-invariant ablation",
        "source_cache": {
            "cic": "data/raw/cic_ids2017_sample.parquet",
            "unsw_train": "data/raw/unsw_nb15_temporal_train.parquet",
            "unsw_test": "data/raw/unsw_nb15_temporal_test.parquet",
        },
        "datasets": {
            "cic_dataset_id": "bvsam/cic-ids-2017",
            "unsw_dataset_id": "lacg030175/UNSW-NB15",
            "unsw_config": "temporal",
            "cic_sample_rows": int(len(cic_raw)),
            "unsw_rows": int(len(unsw_raw)),
        },
        "seed": SEED,
        "shared_row_key": dedup_key,
        "deduplication": {
            "scope": "combined harmonized CIC + UNSW data before splitting",
            "rows_before": int(len(combined)),
            "rows_after": int(len(shared)),
            "exact_duplicates_removed": int(len(combined) - len(shared)),
        },
        "split": {
            "strategy": "stratified, not temporal",
            "test_size": 0.20,
            "in_domain_dataset": "CIC-IDS2017",
            "cross_dataset": "UNSW-NB15",
            "note": "All four variants share the same split; only the feature subset differs.",
        },
        "variants": VARIANTS,
        "row_counts": row_counts,
        "row_counts_identical": True,
        "label": LABEL,
    }
    (OUTPUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
