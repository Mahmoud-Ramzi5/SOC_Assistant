"""Generate a read-only raw-schema and feature-harmonization audit."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "feature_audit.md"
FILES = {
    "CIC-IDS2017": RAW / "cic_ids2017_sample.parquet",
    "UNSW-NB15": RAW / "unsw_nb15_temporal_train.parquet",
}
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]


def fmt(value):
    if pd.isna(value):
        return "<NA>"
    return str(value).replace("|", "\\|")


def schema_table(name: str, frame: pd.DataFrame) -> str:
    lines = [f"### {name} ({len(frame):,} rows)", "", "| Column | dtype | nunique |", "|---|---|---:|"]
    for col in frame.columns:
        lines.append(f"| `{col}` | `{frame[col].dtype}` | {frame[col].nunique(dropna=False):,} |")
    return "\n".join(lines)


def categorical_section(name: str, frame: pd.DataFrame) -> str:
    lines = [f"### {name}", ""]
    cats = frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if not cats:
        return "\n".join(lines + ["No object, string, or category columns are present."])
    for col in cats:
        series = frame[col]
        nunique = series.nunique(dropna=False)
        counts = series.value_counts(dropna=False)
        lines.append(f"**`{col}`** — dtype `{series.dtype}`, nunique `{nunique:,}`.")
        if nunique <= 30:
            items = ", ".join(f"`{fmt(v)}` ({int(n):,})" for v, n in counts.items())
            lines.append(f"Values and frequencies: {items}.")
        else:
            items = ", ".join(f"`{fmt(v)}` ({int(n):,})" for v, n in counts.head(20).items())
            lines.append(f"Top 20 values: {items}. Total nunique: `{nunique:,}`.")
        lines.append("")
    return "\n".join(lines).rstrip()


def top_counts(frame: pd.DataFrame, col: str, n: int = 10) -> str:
    if col not in frame.columns:
        return "`<column absent>`"
    return ", ".join(f"`{fmt(v)}` ({int(c):,})" for v, c in frame[col].value_counts(dropna=False).head(n).items())


def main() -> None:
    frames = {name: pd.read_parquet(path) for name, path in FILES.items()}
    cic = frames["CIC-IDS2017"]
    unsw = frames["UNSW-NB15"]
    cic_n, unsw_n = len(cic), len(unsw)

    report = [
        "# Feature audit: cross-dataset categorical harmonization",
        "",
        "> Read-only audit of the cached raw parquet files. No models, JSON reports, or source pipeline files were modified.",
        "> Provenance: `data/raw/cic_ids2017_sample.parquet` and `data/raw/unsw_nb15_temporal_train.parquet`; dataset identifiers in `data/processed/split_manifest.json` are `bvsam/cic-ids-2017` and `lacg030175/UNSW-NB15` (config `temporal`).",
        "",
        "## Raw schema inventory",
        "",
        schema_table("CIC-IDS2017", cic),
        "",
        schema_table("UNSW-NB15", unsw),
        "",
        "### Categorical and string columns",
        "",
        categorical_section("CIC-IDS2017 categorical columns", cic),
        "",
        categorical_section("UNSW-NB15 categorical columns", unsw),
        "",
        "## Protocol harmonization",
        "",
        "| Dataset | Raw column(s) | dtype | Values / distribution |",
        "|---|---|---|---|",
        "| CIC-IDS2017 | None in cached schema | — | No protocol field is present; the cache contains only seven numeric flow features, `Label`, and `source_file`. |",
        f"| UNSW-NB15 | `proto` | `{unsw['proto'].dtype}` | 133 values; top values are `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), followed by lower-frequency protocol labels. |",
        "",
        "There is no CIC protocol vocabulary in the cached parquet, so the protocol intersection is empty; values such as `tcp`, `udp`, and `icmp` cannot be verified as shared from this cache. The fraction mapped to a shared value is 0.000000 (0.00%) for CIC and 0.000000 (0.00%) for UNSW under an evidence-only mapping. The protocol fields are **not harmonizable from the cached files** because one side has no protocol column.",
        "",
        "## Service/port harmonization",
        "",
        "| Dataset | Raw column(s) | dtype | Values / distribution |",
        "|---|---|---|---|",
        "| CIC-IDS2017 | None in cached schema; no `Destination Port` | — | No port field is present, so no CIC port frequency table or port-to-service resolution can be derived. |",
        f"| UNSW-NB15 | `service` | `{unsw['service'].dtype}` | Full set and frequencies: {', '.join(f'`{fmt(v)}` ({int(c):,})' for v, c in unsw['service'].value_counts(dropna=False).items())}. |",
        "",
        "No UNSW service label can be mapped to a CIC port that appears in this CIC sample because the CIC destination-port field is absent. Therefore, the requested examples (`http` ↔ 80, `ftp` ↔ 21, `ssh` ↔ 22) are standard semantic correspondences, not observed CIC-sample intersections. Fraction of UNSW rows mapped to an observed CIC port is 0.000000 (0.00%); fraction of CIC rows mapped in the reverse direction is 0.000000 (0.00%). Port-to-service resolution would require reconstructing the CIC destination-port vocabulary from a richer CIC raw export; that vocabulary is not present here. The service/port fields are **not harmonizable from these cached files**.",
        "",
        "## State harmonization",
        "",
        "| Dataset | Raw column(s) | dtype | Values / distribution / derivation |",
        "|---|---|---|---|",
        "| CIC-IDS2017 | None; no single state column and no TCP flag-count columns | — | The cached schema has no `SYN Flag Count`, `FIN Flag Count`, `RST Flag Count`, `PSH Flag Count`, `ACK Flag Count`, or `URG Flag Count`; no coarse state can be derived. |",
        f"| UNSW-NB15 | `state` | `{unsw['state'].dtype}` | Full set and frequencies: {', '.join(f'`{fmt(v)}` ({int(c):,})' for v, c in unsw['state'].value_counts(dropna=False).items())}. |",
        "",
        "A shared coarse state vocabulary cannot be derived deterministically because CIC has neither a state label nor the flag counts needed for derivation. Consequently, no `INT`/mid-flow, `FIN`/close, or `RST`/reset equivalence can be validated. Fraction bucketed into a shared coarse vocabulary is 0.000000 (0.00%) for CIC and 0.000000 (0.00%) for UNSW. The state fields are **not harmonizable from these cached files**; a richer CIC export would be required, and any flag-to-state bucketing would need an explicit deterministic rule.",
        "",
        "## Derived numeric candidates",
        "",
        "The CIC cache has exactly seven numeric columns, all of which are already represented by the seven-feature schema after renaming/harmonization. Therefore, there are no additional numeric columns present in both cached datasets that can be added without a richer CIC export.",
        "",
        "| Candidate semantic feature | CIC field in cache | UNSW field(s) | Units/semantics | Cost |",
        "|---|---|---|---|---|",
        "| Existing flow duration | `Flow Duration` | `dur` | Comparable after unit conversion used by the existing harmonizer; already in the 7-feature schema. | Already implemented |",
        "| Existing packet counts | `Total Fwd Packets`, `Total Backward Packets` | `Spkts`, `Dpkts` | Directional packet counts; already in the 7-feature schema. | Already implemented |",
        "| Existing byte counts | `Total Length of Fwd Packets`, `Total Length of Bwd Packets` | `sbytes`, `dbytes` | Directional byte counts; already in the 7-feature schema. | Already implemented |",
        "| Existing mean packet sizes | `Fwd Packet Length Mean`, `Bwd Packet Length Mean` | `smeansz`, `dmeansz` | Directional mean packet sizes; already in the 7-feature schema. | Already implemented |",
        "| Bidirectional byte rate | Not present (`Flow Bytes/s` absent) | `rate`, `sload`, `dload` | Candidate semantics differ and the CIC source field is absent. | Requires domain mapping |",
        "| Header length | Not present | No direct header-length field identified in this cache | No CIC counterpart. | Requires domain mapping |",
        "| TTL | Not present | `sttl`, `dttl` | No direct CIC counterpart. | Requires domain mapping |",
        "| TCP timing / handshake | Not present (`tcprtt`, `synack` absent) | `tcprtt`, `synack`, `ackdat` | No CIC counterpart. | Requires domain mapping |",
        "",
        "## Unknown fraction summary",
        "",
        "| Field | CIC mapped % | UNSW mapped % | CIC top unmapped | UNSW top unmapped |",
        "|---|---:|---:|---|---|",
        f"| protocol | 0.00% ({cic_n:,} unmapped) | 0.00% ({unsw_n:,} unmapped) | `<protocol column absent>` ({cic_n:,}) | {top_counts(unsw, 'proto')} |",
        f"| service | 0.00% ({cic_n:,} unmapped) | 0.00% ({unsw_n:,} unmapped) | `<Destination Port column absent>` ({cic_n:,}) | {top_counts(unsw, 'service')} |",
        f"| state | 0.00% ({cic_n:,} unmapped) | 0.00% ({unsw_n:,} unmapped) | `<state/flag columns absent>` ({cic_n:,}) | {top_counts(unsw, 'state')} |",
        "",
        "The UNSW unmapped counts above use an empty shared vocabulary forced by the absent CIC source fields; they do not claim that the UNSW labels are intrinsically unknown. They quantify what this cached CIC sample can support.",
        "",
        "## Feasibility verdict",
        "",
        "**Low overlap:** one or more fields has <70% coverage on either side, or the semantic mapping requires reconstruction of a vocabulary not present in one dataset. Categorical expansion is unlikely to bridge the gap; Path C (combined-data training with domain adaptation) is the appropriate next step.",
        "",
        "The verdict is Low overlap because protocol, service/port, and state all have 0.00% observed shared-vocabulary coverage on both sides in the cached evidence: CIC lacks all three source field families, while UNSW coverage cannot be validated against CIC values.",
        "",
        "## Proposed v2 schema",
        "",
        "No proposed categorical v2 schema is specified because the required CIC source fields are absent and the verdict is Low overlap. Adding `protocol_cat`, `service_cat`, or `state_cat` would require acquiring a richer CIC raw export and defining auditable mappings first.",
    ]
    OUT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
