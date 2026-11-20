"""Prepare leakage-safe 10-feature data using global 7-feature deduplication."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.leakage_check_v2b import BASE_FEATURES, FEATURES, LABEL, load_harmonized
except ModuleNotFoundError:
    from leakage_check_v2b import BASE_FEATURES, FEATURES, LABEL, load_harmonized

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed" / "v2b"


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined, source_meta = load_harmonized()
    new_features = FEATURES[7:]
    key7 = BASE_FEATURES + [LABEL]
    key10 = FEATURES + [LABEL]

    # Preserve v1's global seven-feature deduplication. Normalize infinities before
    # aggregating so invalid rates become missing values handled by the model imputer.
    for feature in new_features:
        combined.loc[np.isinf(combined[feature]), feature] = np.nan
    before = len(combined)
    dedup7 = combined.drop_duplicates(subset=key7, keep="first").reset_index(drop=True)
    rows_after_7 = len(dedup7)

    aggregation = combined.groupby(key7, dropna=False, sort=False)[new_features].median().reset_index()
    aggregation_counts = combined.groupby(key7, dropna=False, sort=False).size().rename("source_match_count").reset_index()
    aggregation_count = int((aggregation_counts["source_match_count"] > 1).sum())
    dedup7 = dedup7.drop(columns=new_features).merge(aggregation, on=key7, how="left", validate="one_to_one")
    dedup7 = dedup7.merge(aggregation_counts, on=key7, how="left", validate="one_to_one")

    cic_dedup = dedup7[dedup7["dataset_source"].eq("CIC-IDS2017")].copy()
    unsw_dedup = dedup7[dedup7["dataset_source"].eq("UNSW-NB15")].copy()
    train, test = train_test_split(cic_dedup, test_size=0.20, stratify=cic_dedup[LABEL], random_state=42)
    frames = {
        "train": train[FEATURES + [LABEL]],
        "test": test[FEATURES + [LABEL]],
        "test_cross": unsw_dedup[FEATURES + [LABEL]],
    }
    expected = {"train": 59589, "test": 14898, "test_cross": 123727}
    row_counts = {name: len(frame) for name, frame in frames.items()}
    if row_counts != expected:
        raise AssertionError(f"v2b row counts differ from v1: {row_counts} != {expected}")

    nan_counts = {name: {feature: int(frame[feature].isna().sum()) for feature in new_features} for name, frame in frames.items()}
    nan_rates = {name: {feature: nan_counts[name][feature] / len(frame) for feature in new_features} for name, frame in frames.items()}
    for name, rates in nan_rates.items():
        for feature, rate in rates.items():
            if rate > 0.10:
                raise AssertionError(f"{feature} NaN rate exceeds 10% after aggregation on {name}: {rate:.6f}")

    for name, frame in frames.items():
        frame.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
    manifest = {
        "methodology": "global 7-feature+label deduplication followed by median aggregation of new features across all matching source rows",
        "dedup_key": key7,
        "aggregation_features": new_features,
        "aggregation_method": "median across 7-feature-identical source rows",
        "aggregation_count_7_tuples_with_multiple_source_matches": aggregation_count,
        "source_match_count_distribution": {
            "max": int(aggregation_counts["source_match_count"].max()),
            "rows_with_one_match": int((aggregation_counts["source_match_count"] == 1).sum()),
            "rows_with_multiple_matches": aggregation_count,
        },
        "source_meta": source_meta,
        "unit_checks": {
            "unsw_dur_unit": "seconds",
            "unsw_dur_median_seconds": source_meta["unsw_dur_median_seconds"],
            "unsw_dur_conversion_applied": None,
            "cic_flow_bytes_inf_before_nan": source_meta["cic_flow_bytes_inf"],
            "cic_flow_bytes_nan_before_nan": source_meta["cic_flow_bytes_nan"],
            "infinity_handling": "replace infinity with NaN before median aggregation; downstream imputer handles missing values",
        },
        "row_counts": row_counts,
        "attack_counts": {name: int(frame[LABEL].sum()) for name, frame in frames.items()},
        "nan_counts_after_aggregation": nan_counts,
        "nan_rates_after_aggregation": nan_rates,
        "sha256": {name: sha256(OUT_DIR / f"{name}.parquet") for name in frames},
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    (OUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
