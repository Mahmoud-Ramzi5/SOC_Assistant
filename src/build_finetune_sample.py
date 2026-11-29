"""Build the stratified UNSW sample for the v3 fine-tuning experiment."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from prepare_data import FEATURES, LABEL, harmonize_unsw
except ModuleNotFoundError:
    from src.prepare_data import FEATURES, LABEL, harmonize_unsw

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "data" / "raw" / "unsw_nb15_temporal_train.parquet"
OUT_DIR = ROOT / "data" / "processed" / "v3_finetune"
OUT_PATH = OUT_DIR / "train.parquet"
MANIFEST_PATH = OUT_DIR / "sampling_manifest.json"
RANDOM_STATE = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fine_tune_fraction(n_family_rows: int) -> float:
    return min(max(0.05, 150.0 / n_family_rows), 0.5)


def main() -> None:
    raw = pd.read_parquet(SOURCE_PATH)
    harmonized = harmonize_unsw(raw)
    if harmonized[LABEL].isna().any() or harmonized["raw_label"].isna().any():
        raise AssertionError("label or raw_label contains NaN after harmonization")
    feature_nan_counts = harmonized[FEATURES].isna().sum().to_dict()

    attack = harmonized.loc[harmonized[LABEL].astype(int).eq(1)].copy()
    normal = harmonized.loc[harmonized[LABEL].astype(int).eq(0)].copy()
    sampled_parts: list[pd.DataFrame] = []
    family_manifest: dict[str, dict[str, int | float]] = {}
    n_attack_sample = 0

    for raw_label in sorted(attack["raw_label"].astype(str).unique().tolist()):
        family = attack.loc[attack["raw_label"].astype(str).eq(raw_label)].copy()
        n_train_rows = int(len(family))
        fraction = fine_tune_fraction(n_train_rows)
        n_sampled = int(math.ceil(fraction * n_train_rows))
        sample = family.sample(n=n_sampled, random_state=RANDOM_STATE)
        sampled_parts.append(sample)
        n_attack_sample += n_sampled
        family_manifest[raw_label] = {
            "n_train_rows": n_train_rows,
            "fraction_applied": float(fraction),
            "n_sampled": n_sampled,
        }

    n_normal_sample = min(n_attack_sample, len(normal))
    normal_sample = normal.sample(n=n_normal_sample, random_state=RANDOM_STATE)
    sampled_parts.append(normal_sample)

    sampled = pd.concat(sampled_parts, ignore_index=True)
    output_columns = FEATURES + [LABEL, "raw_label"]
    sampled = sampled[output_columns]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sampled.to_parquet(OUT_PATH, index=False)

    manifest = {
        "source_parquet": str(SOURCE_PATH.relative_to(ROOT)),
        "source_parquet_sha256": sha256(SOURCE_PATH),
        "random_state": RANDOM_STATE,
        "sampling_rule": "min(max(0.05, 150.0 / n_family_rows), 0.5); ceil(fraction * n) for attacks; Normal count equals total attack sample",
        "per_family": family_manifest,
        "normal": {
            "n_train_rows": int(len(normal)),
            "fraction_applied": None,
            "n_sampled": int(n_normal_sample),
        },
        "n_attack_sample": int(n_attack_sample),
        "n_normal_sample": int(n_normal_sample),
        "total_sampled_rows": int(len(sampled)),
        "feature_nan_counts_after_harmonization": {k: int(v) for k, v in feature_nan_counts.items()},
        "columns": output_columns,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    failures: list[str] = []
    for family, values in family_manifest.items():
        if values["n_train_rows"] >= 155 and values["n_sampled"] < 150:
            failures.append(f"{family}: n_sampled={values['n_sampled']} < 150")
    if abs(n_normal_sample - n_attack_sample) > 1:
        failures.append(f"n_normal_sample={n_normal_sample} != n_attack_sample={n_attack_sample}")
    n_train_total = len(harmonized)
    lower = int(0.05 * n_train_total)
    upper = int(0.10 * n_train_total)
    if not lower <= len(sampled) <= upper:
        failures.append(
            f"total sample {len(sampled)} outside 5-10% of train [{lower}, {upper}] — "
            "check the per-family fractions or the Normal-matching rule"
        )
    if sampled[LABEL].isna().any() or sampled["raw_label"].isna().any():
        failures.append("sampled label/raw_label contains NaN")
    if sampled[FEATURES].isna().any().any():
        failures.append(f"sampled feature NaNs: {sampled[FEATURES].isna().sum().to_dict()}")
    if failures:
        raise AssertionError("sampling assertions failed: " + "; ".join(failures))

    assert lower <= len(sampled) <= upper, (
        f"total sample {len(sampled)} outside 5-10% of train "
        f"[{lower}, {upper}] — check the per-family fractions or the "
        "Normal-matching rule"
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
