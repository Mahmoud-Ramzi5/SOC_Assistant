"""Prepare Path 3.1 behavioral-feature variants without changing v1/v4 data."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfFileSystem

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "v4_p31"
REPORTS = ROOT / "reports"
CIC_ID = "bvsam/cic-ids-2017"
CIC_FEATURE_FILES = "machine_learning"
BASE = [
    "flow_duration_seconds", "src_packets", "dst_packets", "src_bytes",
    "dst_bytes", "src_mean_packet_bytes", "dst_mean_packet_bytes",
]
LABEL = "label"
KEY = BASE + [LABEL]
IAT = ["flow_iat_mean", "flow_iat_std", "fwd_iat_mean", "bwd_iat_mean"]
FLAGS = ["syn_flag_count", "fin_flag_count", "rst_flag_count", "psh_flag_count", "ack_flag_count", "urg_flag_count"]
VARIANTS = {
    "v7": BASE,
    "v7_iat": BASE + IAT,
    "v7_flags": BASE + FLAGS,
    "v7_iat_flags": BASE + IAT + FLAGS,
    "v7_no_port": BASE,
}

CIC_ALIASES = {
    "flow_duration_seconds": ["Flow Duration"],
    "src_packets": ["Total Fwd Packets"], "dst_packets": ["Total Backward Packets"],
    "src_bytes": ["Total Length of Fwd Packets"], "dst_bytes": ["Total Length of Bwd Packets"],
    "src_mean_packet_bytes": ["Fwd Packet Length Mean"], "dst_mean_packet_bytes": ["Bwd Packet Length Mean"],
    "flow_iat_mean": ["Flow IAT Mean"], "flow_iat_std": ["Flow IAT Std"],
    "fwd_iat_mean": ["Fwd IAT Mean"], "bwd_iat_mean": ["Bwd IAT Mean"],
    "syn_flag_count": ["SYN Flag Count"], "fin_flag_count": ["FIN Flag Count"],
    "rst_flag_count": ["RST Flag Count"], "psh_flag_count": ["PSH Flag Count"],
    "ack_flag_count": ["ACK Flag Count"], "urg_flag_count": ["URG Flag Count"],
    "dst_port": ["Destination Port"], "raw_label": ["Label"],
}
UNSW_ALIASES = {
    "flow_duration_seconds": ["dur"], "src_packets": ["Spkts"], "dst_packets": ["Dpkts"],
    "src_bytes": ["sbytes"], "dst_bytes": ["dbytes"], "src_mean_packet_bytes": ["smean", "smeansz"],
    "dst_mean_packet_bytes": ["dmean", "dmeansz"], "flow_iat_mean": ["Sintpkt"],
    "flow_iat_std": ["Sjit"], "fwd_iat_mean": ["Dintpkt"], "bwd_iat_mean": ["djit"],
    "syn_flag_count": ["synack"], "fin_flag_count": ["tcprtt"], "rst_flag_count": ["ackdat"],
    "psh_flag_count": [], "ack_flag_count": [], "urg_flag_count": [],
    "dst_port": [],
    "raw_label": ["attack_cat"],
}
CSE_ALIASES = {
    "flow_duration_seconds": ["Flow Duration"], "src_packets": ["Tot Fwd Pkts"], "dst_packets": ["Tot Bwd Pkts"],
    "src_bytes": ["TotLen Fwd Pkts"], "dst_bytes": ["TotLen Bwd Pkts"],
    "src_mean_packet_bytes": ["Fwd Pkt Len Mean"], "dst_mean_packet_bytes": ["Bwd Pkt Len Mean"],
    "flow_iat_mean": ["Flow IAT Mean"], "flow_iat_std": ["Flow IAT Std"],
    "fwd_iat_mean": ["Fwd IAT Mean"], "bwd_iat_mean": ["Bwd IAT Mean"],
    "syn_flag_count": ["SYN Flag Cnt"], "fin_flag_count": ["FIN Flag Cnt"],
    "rst_flag_count": ["RST Flag Cnt"], "psh_flag_count": ["PSH Flag Cnt"],
    "ack_flag_count": ["ACK Flag Cnt"], "urg_flag_count": ["URG Flag Cnt"],
    "dst_port": ["Dst Port"], "raw_label": ["Label"],
}


def key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def resolve(frame: pd.DataFrame, aliases: list[str], field: str, source: str) -> tuple[pd.Series, str]:
    lookup = {key(c): c for c in frame.columns}
    for alias in aliases:
        if key(alias) in lookup:
            return frame[lookup[key(alias)]], str(lookup[key(alias)])
    raise KeyError(f"{source}: no confident alias for {field}; candidates={aliases}; columns={list(frame.columns)}")


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def label_cic(value: object) -> int:
    return 0 if str(value).strip().lower() in {"benign", "normal", "0", "false", "negative", ""} else 1


def harmonize(frame: pd.DataFrame, aliases: dict[str, list[str]], source: str, duration_scale: float, unsw_proxy: bool = False) -> tuple[pd.DataFrame, dict]:
    out = pd.DataFrame(index=frame.index)
    resolved = {}
    for field in BASE + IAT + ["dst_port", "raw_label"]:
        if field == "dst_port" and not aliases[field]:
            out[field] = np.nan
            resolved[field] = "absent_not_used"
            continue
        series, actual = resolve(frame, aliases[field], field, source)
        out[field] = series.astype("string") if field == "raw_label" else numeric(series)
        resolved[field] = actual
    for field in FLAGS:
        if aliases.get(field):
            series, actual = resolve(frame, aliases[field], field, source)
            out[field] = numeric(series)
            resolved[field] = actual
        else:
            out[field] = 0.0
            resolved[field] = "constant_zero_missing_proxy"
    out["flow_duration_seconds"] = out["flow_duration_seconds"] / duration_scale
    header_rows = out["raw_label"].astype("string").str.strip().str.lower().eq("label")
    out = out.loc[~header_rows].copy()
    if source == "UNSW-NB15":
        out[LABEL] = numeric(resolve(frame, ["label"], LABEL, source)[0]).astype("Int64")
        resolved[LABEL] = "label"
    else:
        out[LABEL] = out["raw_label"].map(label_cic).astype("int8")
    out = out.replace([np.inf, -np.inf], np.nan)
    out["raw_label"] = out["raw_label"].astype("string").fillna("")
    return out.reset_index(drop=True), {"source": source, "resolved_aliases": resolved, "unsw_flag_proxy_note": "synack -> syn_flag_count; tcprtt -> fin_flag_count; ackdat -> rst_flag_count; psh/ack/urg flag proxies unavailable and set to constant zero" if unsw_proxy else None}


def aggregate(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(frame)
    numeric_cols = BASE + IAT + FLAGS + ["dst_port"]
    agg = {c: "median" for c in numeric_cols}
    agg["raw_label"] = "first"
    out = frame.groupby(KEY, dropna=False, as_index=False).agg(agg)
    return out, before - len(out)


def load_cic() -> tuple[pd.DataFrame, dict]:
    fs = HfFileSystem()
    paths = sorted(fs.glob(f"datasets/{CIC_ID}/{CIC_FEATURE_FILES}/*.parquet"))
    needed = sorted(set(sum(CIC_ALIASES.values(), [])))
    parts = []
    for path in paths:
        frame = pd.read_parquet("hf://" + path, columns=needed)
        frame["source_file"] = Path(path).name
        parts.append(frame)
    full = pd.concat(parts, ignore_index=True)
    sampled = full.sample(n=min(100_000, len(full)), random_state=SEED).reset_index(drop=True)
    return harmonize(sampled, CIC_ALIASES, "CIC-IDS2017", 1_000_000)[0], {"dataset_id": CIC_ID, "files": len(paths), "full_rows": len(full), "sample_rows": len(sampled), "sample_seed": SEED}


def load_unsw() -> tuple[pd.DataFrame, dict]:
    train = pd.read_parquet(RAW / "unsw_nb15_temporal_train.parquet")
    test = pd.read_parquet(RAW / "unsw_nb15_temporal_test.parquet")
    full = pd.concat([train, test], ignore_index=True)
    return harmonize(full, UNSW_ALIASES, "UNSW-NB15", 1.0, unsw_proxy=True)[0], {"config": "temporal", "train_rows": len(train), "test_rows": len(test), "rows": len(full)}


def load_cse() -> tuple[pd.DataFrame, dict]:
    files = sorted((RAW / "cse_cic_ids2018").glob("*_sample200000.csv"))
    needed = sorted(set(sum(CSE_ALIASES.values(), [])))
    parts = []
    for path in files:
        frame = pd.read_csv(path, usecols=lambda c: c in needed)
        parts.append(frame)
    full = pd.concat(parts, ignore_index=True)
    result, _ = harmonize(full, CSE_ALIASES, "CSE-CIC-IDS2018", 1_000_000)
    return result, {"files": [p.name for p in files], "rows": len(full)}


def join_target(target: pd.DataFrame, enriched: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    enriched, duplicates = aggregate(enriched)
    extras = IAT + FLAGS + ["dst_port", "raw_label"]
    lookup = enriched[KEY + extras]
    merged = target.merge(lookup, on=KEY, how="left", suffixes=("", "_source"), validate="one_to_one")
    missing = {c: int(merged[c].isna().sum()) for c in extras if c in merged.columns}
    if any(missing.get(c, 0) for c in IAT + FLAGS):
        raise AssertionError(f"{source}: enriched join missing rows: {missing}")
    return merged, {"source": source, "target_rows": len(target), "source_rows_after_aggregation": len(enriched), "source_duplicates_aggregated": duplicates, "missing_after_join": missing}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    cic_extra, cic_meta = load_cic()
    unsw_extra, unsw_meta = load_unsw()
    cse_extra, cse_meta = load_cse()
    cic_train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    cic_test = pd.read_parquet(ROOT / "data/processed/test.parquet")
    unsw_test = pd.read_parquet(ROOT / "data/processed/test_cross.parquet")
    cse_test = pd.read_parquet(ROOT / "data/processed/v4_cse2018/test.parquet")
    cic_train_e, cic_train_join = join_target(cic_train, cic_extra, "CIC train")
    cic_test_e, cic_test_join = join_target(cic_test, cic_extra, "CIC test")
    unsw_test_e, unsw_join = join_target(unsw_test, unsw_extra, "UNSW test")
    cse_test_e, cse_join = join_target(cse_test, cse_extra, "CSE test")
    frames = {"CIC-2017 train": cic_train_e, "CIC-2017 test": cic_test_e, "UNSW-NB15 test": unsw_test_e, "CSE-2018 test": cse_test_e}
    nan_audit = {}
    for name, frame in frames.items():
        nan_audit[name] = {c: float(frame[c].isna().mean()) for c in IAT + FLAGS}
    exceeded = {ds: {f: r for f, r in rates.items() if r > 0.20} for ds, rates in nan_audit.items()}
    exceeded = {ds: rates for ds, rates in exceeded.items() if rates}
    if exceeded:
        raise AssertionError(f"new feature NaN rate exceeds 20%: {exceeded}")
    aliases = {
        "experiment": "v4 Path 3.1 behavioral feature expansion",
        "features": {"base": BASE, "iat": IAT, "flags": FLAGS, "port_negative_control": "dst_port is extracted for audit but not included in any variant; v7_no_port equals v7"},
        "sources": {"CIC-IDS2017": cic_meta, "UNSW-NB15": unsw_meta, "CSE-CIC-IDS2018": cse_meta},
        "source_aliases": {"CIC-IDS2017": CIC_ALIASES, "UNSW-NB15": UNSW_ALIASES, "CSE-CIC-IDS2018": CSE_ALIASES},
        "unsw_substitution": "UNSW has no direct TCP flag counts: synack, tcprtt, and ackdat are used as proxies for SYN, FIN, and RST features; PSH, ACK, and URG proxy columns are absent and set to constant zero.",
        "joins": {"CIC_train": cic_train_join, "CIC_test": cic_test_join, "UNSW_test": unsw_join, "CSE_test": cse_join},
        "nan_rates": nan_audit,
        "aggregation": "Remaining duplicate source keys are aggregated by median for numeric expansion columns; target row sets are inherited from v1/v4 seven-feature-plus-label datasets.",
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
    }
    alias_path = REPORTS / "v4_p31_feature_alias_map.json"
    alias_path.write_text(json.dumps(aliases, indent=2, default=str) + "\n", encoding="utf-8")
    manifest = {"features": VARIANTS, "key": KEY, "variant_rows": {}, "alias_map": str(alias_path.relative_to(ROOT)), "alias_map_sha256": sha256(alias_path)}
    for variant, features in VARIANTS.items():
        for split, frame in [("train", cic_train_e), ("test", cic_test_e), ("test_cross", unsw_test_e), ("test_cse2018", cse_test_e)]:
            out = frame[features + [LABEL]].copy()
            path = OUT / f"{variant}_{split}_p31.parquet"
            out.to_parquet(path, index=False)
            manifest["variant_rows"].setdefault(variant, {})[split] = {"rows": len(out), "sha256": sha256(path)}
    manifest_path = OUT / "split_manifest_p31.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"alias_map": str(alias_path), "manifest": str(manifest_path), "nan_exceeded": exceeded, "variant_rows": manifest["variant_rows"]}, indent=2))


if __name__ == "__main__":
    main()
