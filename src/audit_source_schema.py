"""Read-only audit of the full CIC source schema and cross-dataset mappings."""
from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "feature_audit.md"
UNSW_PATH = ROOT / "data" / "raw" / "unsw_nb15_temporal_train.parquet"
REPO_GLOB = "datasets/bvsam/cic-ids-2017/machine_learning/*.parquet"

PORT_TO_SERVICE = {
    20: "ftp", 21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns",
    67: "dhcp", 68: "dhcp", 80: "http", 110: "pop3", 143: "imap",
    161: "snmp", 443: "ssl", 194: "irc", 1812: "radius",
}
CLEAR_STATES = {"CON", "INT", "FIN", "RST"}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def fmt(value) -> str:
    if pd.isna(value):
        return "<NA>"
    return str(value).replace("|", "\\|")


def counts(series: pd.Series, limit: int | None = None) -> str:
    items = series.value_counts(dropna=False)
    if limit is not None:
        items = items.head(limit)
    return ", ".join(f"`{fmt(v)}` ({int(n):,})" for v, n in items.items())


def top_unmapped(series: pd.Series, allowed: set[str], limit: int = 10) -> str:
    unmapped = series[~series.isin(allowed)]
    return counts(unmapped, limit) if len(unmapped) else "None"


def service_from_port(port) -> str:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return "unknown"
    if p in PORT_TO_SERVICE:
        return PORT_TO_SERVICE[p]
    if p < 1024:
        return "system"
    return "ephemeral"


def derive_state(row) -> str:
    if row["SYN Flag Count"] > 0 and row["ACK Flag Count"] == 0:
        return "CON"
    if row["ACK Flag Count"] > 0 and row["FIN Flag Count"] == 0 and row["RST Flag Count"] == 0:
        return "INT"
    if row["FIN Flag Count"] > 0:
        return "FIN"
    if row["RST Flag Count"] > 0:
        return "RST"
    return "UNKNOWN"


def pct(n: int, d: int) -> str:
    return f"{n / d:.6f} ({100 * n / d:.2f}%)"


def appendix_prior_unsw() -> list[str]:
    return [
        "## Appendix: prior (cache-only) audit",
        "",
        "The following UNSW schema and categorical distributions are preserved verbatim from the prior cache-only audit. The prior CIC-side conclusions were superseded because that audit used the filtered CIC cache.",
        "",
        "### UNSW-NB15 (175,341 rows)",
        "",
        "| Column | dtype | nunique |",
        "|---|---|---:|",
        "| `ackdat` | `float64` | 37,708 |",
        "| `attack_cat` | `str` | 10 |",
        "| `ct_dst_ltm` | `int64` | 50 |",
        "| `ct_dst_sport_ltm` | `int64` | 32 |",
        "| `ct_dst_src_ltm` | `int64` | 54 |",
        "| `ct_flw_http_mthd` | `int64` | 11 |",
        "| `ct_ftp_cmd` | `int64` | 4 |",
        "| `ct_src_dport_ltm` | `int64` | 47 |",
        "| `ct_src_ltm` | `int64` | 50 |",
        "| `ct_srv_dst` | `int64` | 52 |",
        "| `ct_srv_src` | `int64` | 52 |",
        "| `ct_state_ttl` | `int64` | 5 |",
        "| `dbytes` | `int64` | 6,660 |",
        "| `Dintpkt` | `float64` | 74,245 |",
        "| `djit` | `float64` | 76,831 |",
        "| `dload` | `float64` | 77,474 |",
        "| `dloss` | `int64` | 370 |",
        "| `dmeansz` | `int64` | 1,328 |",
        "| `Dpkts` | `int64` | 443 |",
        "| `dtcpb` | `int64` | 75,089 |",
        "| `dttl` | `int64` | 6 |",
        "| `dur` | `float64` | 74,039 |",
        "| `dwin` | `int64` | 7 |",
        "| `is_ftp_login` | `int64` | 4 |",
        "| `is_sm_ips_ports` | `int64` | 2 |",
        "| `label` | `int64` | 2 |",
        "| `proto` | `str` | 133 |",
        "| `rate` | `float64` | 76,991 |",
        "| `response_body_len` | `int64` | 2,386 |",
        "| `sbytes` | `int64` | 7,214 |",
        "| `service` | `str` | 13 |",
        "| `Sintpkt` | `float64` | 76,161 |",
        "| `Sjit` | `float64` | 77,532 |",
        "| `sload` | `float64` | 80,885 |",
        "| `sloss` | `int64` | 409 |",
        "| `smeansz` | `int64` | 1,357 |",
        "| `Spkts` | `int64` | 480 |",
        "| `state` | `str` | 9 |",
        "| `stcpb` | `int64` | 75,265 |",
        "| `sttl` | `int64` | 11 |",
        "| `swin` | `int64` | 13 |",
        "| `synack` | `float64` | 40,142 |",
        "| `tcprtt` | `float64` | 43,319 |",
        "| `trans_depth` | `int64` | 11 |",
        "",
        "### UNSW-NB15 categorical columns",
        "",
        "**`attack_cat`** — dtype `str`, nunique `10`.",
        "Values and frequencies: `Normal` (56,000), `Generic` (40,000), `Exploits` (33,393), `Fuzzers` (18,184), `DoS` (12,264), `Reconnaissance` (10,491), `Analysis` (2,000), `Backdoor` (1,746), `Shellcode` (1,133), `Worms` (130).",
        "",
        "**`proto`** — dtype `str`, nunique `133`.",
        "Top 20 values: `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), `sctp` (1,150), `any` (300), `gre` (225), `sun-nd` (201), `swipe` (201), `mobile` (201), `pim` (201), `ipv6` (201), `rsvp` (200), `sep` (193), `ib` (101), `ddp` (100), `ipv6-frag` (100), `cftp` (100), `wsn` (100). Total nunique: `133`.",
        "",
        "**`service`** — dtype `str`, nunique `13`.",
        "Values and frequencies: `-` (94,168), `dns` (47,294), `http` (18,724), `smtp` (5,058), `ftp-data` (3,995), `ftp` (3,428), `ssh` (1,302), `pop3` (1,105), `dhcp` (94), `snmp` (80), `ssl` (56), `irc` (25), `radius` (12).",
        "",
        "**`state`** — dtype `str`, nunique `9`.",
        "Values and frequencies: `INT` (82,275), `FIN` (77,825), `CON` (13,152), `REQ` (1,991), `RST` (83), `ECO` (12), `PAR` (1), `URN` (1), `no` (1).",
    ]


def main() -> None:
    fs = HfFileSystem()
    paths = sorted(fs.glob(REPO_GLOB))
    if not paths:
        raise RuntimeError(f"No CIC parquet files found for {REPO_GLOB}")
    first_path = paths[0]
    cic_full = pd.read_parquet(f"hf://{first_path}")
    unsw = pd.read_parquet(UNSW_PATH)

    normalized = {norm(c): c for c in cic_full.columns}
    requested = [
        ("Protocol", "Protocol"),
        ("Destination port", "Destination Port"),
        ("Source port", "Source Port"),
        ("TCP flag: SYN", "SYN Flag Count"),
        ("TCP flag: FIN", "FIN Flag Count"),
        ("TCP flag: RST", "RST Flag Count"),
        ("TCP flag: PSH", "PSH Flag Count"),
        ("TCP flag: ACK", "ACK Flag Count"),
        ("TCP flag: URG", "URG Flag Count"),
        ("Byte rate: Flow Bytes/s", "Flow Bytes/s"),
        ("Byte rate: Flow Packets/s", "Flow Packets/s"),
        ("Timing: Flow IAT Mean", "Flow IAT Mean"),
        ("Timing: Flow IAT Std", "Flow IAT Std"),
        ("Timing: Active Mean", "Active Mean"),
        ("Timing: Idle Mean", "Idle Mean"),
        ("Header: Fwd Header Length", "Fwd Header Length"),
        ("Header: Bwd Header Length", "Bwd Header Length"),
        ("Header: Min Packet Length", "Min Packet Length"),
        ("Header: Max Packet Length", "Max Packet Length"),
    ]
    resolved = {}
    for label, target in requested:
        resolved[label] = normalized.get(norm(target))
    survived = [c for c in [v for v in resolved.values() if v] if c not in {"Label"}]
    if "Label" in cic_full.columns:
        survived.append("Label")
    sample = pd.read_parquet(f"hf://{first_path}", columns=survived)
    sample = sample.sample(n=min(100_000, len(sample)), random_state=42)

    cic_protocol = None
    unsw_proto = unsw["proto"].astype(str).str.lower()
    protocol_allowed = set()
    service_values = sample[resolved["Destination port"]].map(service_from_port)
    unsw_service = unsw["service"].astype(str)
    state_values = sample.apply(derive_state, axis=1)
    unsw_state = unsw["state"].astype(str)

    protocol_n = len(sample)
    service_mapped_cic = int(service_values.isin(set(unsw_service)).sum())
    service_mapped_unsw = int(unsw_service.isin(set(service_values)).sum())
    state_mapped_cic = int(state_values.isin(CLEAR_STATES).sum())
    state_mapped_unsw = int(unsw_state.isin(CLEAR_STATES).sum())

    flag_names = [resolved[f"TCP flag: {x}"] for x in ["SYN", "FIN", "RST", "PSH", "ACK", "URG"]]
    lines = [
        "# Feature audit: corrected CIC source-schema harmonization",
        "",
        "> **Corrected audit.** The prior version read `data/raw/cic_ids2017_sample.parquet`, which `prepare_data.py` produced with an 8-column filter. This version reads the CIC source schema directly without column filtering.",
        "> Read-only with respect to `data/` and `models/`. Source: `bvsam/cic-ids-2017`, files under `machine_learning/`; UNSW side: `data/raw/unsw_nb15_temporal_train.parquet`.",
        "",
        "## A. CIC-IDS2017 source schema",
        "",
        f"The source file selected by sorted order is `{first_path.rsplit('/', 1)[-1]}`. `HfFileSystem.glob` found `{len(paths)}` CIC parquet files. The first file has **{len(cic_full.columns)} columns** and `{len(cic_full):,}` rows. The full source column list is below.",
        "",
        "| # | Column | dtype | nunique |",
        "|---:|---|---|---:|",
    ]
    for i, c in enumerate(cic_full.columns, 1):
        lines.append(f"| {i} | `{c}` | `{cic_full[c].dtype}` | {cic_full[c].nunique(dropna=False):,} |")
    lines += ["", "### A.4 Requested field presence", "", "| Semantic field | Requested name | Resolved source column | dtype |", "|---|---|---|---|"]
    for label, target in requested:
        col = resolved[label]
        lines.append(f"| {label} | `{target}` | {f'`{col}`' if col else '**ABSENT**'} | {f'`{cic_full[col].dtype}`' if col else '—'} |")
    lines += [
        "",
        "`Protocol` and `Source Port` are absent from the source schema. Destination port, all six requested TCP flag counts, both requested rate fields, all four timing fields, and all four requested header fields are present.",
        "",
        "## B. CIC distributions",
        "",
        f"The distribution read used only the surviving requested columns plus `Label`, then sampled `{len(sample):,}` rows with `random_state=42` from the first source file.",
        "",
        "### Protocol",
        "",
        "`Protocol` is absent from the source schema, so no CIC protocol distribution can be computed. No integer IANA mapping is applicable.",
        "",
        "### Destination port",
        "",
        f"Top 20 `Destination Port` values in the bounded sample: {counts(sample[resolved['Destination port']], 20)}.",
        "",
        "### Derived coarse state",
        "",
        "Exact deterministic rule, applied in this order: (1) `CON` if `SYN Flag Count > 0` and `ACK Flag Count == 0`; (2) `INT` if `ACK Flag Count > 0` and `FIN Flag Count == 0` and `RST Flag Count == 0`; (3) `FIN` if `FIN Flag Count > 0`; (4) `RST` if `RST Flag Count > 0`; (5) `UNKNOWN` otherwise. Overlapping rows therefore use the first matching rule.",
        "",
        f"Derived state distribution: {counts(state_values)}. UNKNOWN fraction: {pct(int((state_values == 'UNKNOWN').sum()), len(state_values))}.",
        "",
        "## C. Three-way intersection with UNSW-NB15",
        "",
        "### C.1 Protocol",
        "",
        "CIC has no `Protocol` column, so its canonical protocol vocabulary is empty. The UNSW vocabulary is compared against that empty set; no IANA integer mapping is needed on the CIC side.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        "| fraction_mapped_cic | 0.000000 (0.00%) |",
        "| fraction_mapped_unsw | 0.000000 (0.00%) |",
        f"| top unmapped CIC values | `<Protocol column absent>` ({len(sample):,} rows) |",
        f"| top unmapped UNSW values | {counts(unsw_proto, 10)} |",
        "",
        "### C.2 Service/port",
        "",
        "Fixed port-to-service map: 20/21→`ftp`, 22→`ssh`, 23→`telnet`, 25→`smtp`, 53→`dns`, 67/68→`dhcp`, 80→`http`, 110→`pop3`, 143→`imap`, 161→`snmp`, 443→`ssl`, 194→`irc`, 1812→`radius`; ports below 1024 not otherwise mapped→`system`; ports ≥1024 not otherwise mapped→`ephemeral`.",
        "",
        f"Derived CIC service distribution: {counts(service_values)}.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| fraction_mapped_cic | {pct(service_mapped_cic, len(sample))} |",
        f"| fraction_mapped_unsw | {pct(service_mapped_unsw, len(unsw))} |",
        f"| top unmapped CIC values | {top_unmapped(service_values, set(unsw_service))} |",
        f"| top unmapped UNSW values | {top_unmapped(unsw_service, set(service_values))} |",
        "",
        "### C.3 State",
        "",
        "Only clear equivalences are used: `CON`↔`CON`, `INT`↔`INT`, `FIN`↔`FIN`, and `RST`↔`RST`. `UNKNOWN` is not mapped, and UNSW `ECO`, `PAR`, `URN`, `no`, and `REQ` are not mapped.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| fraction_mapped_cic | {pct(state_mapped_cic, len(sample))} |",
        f"| fraction_mapped_unsw | {pct(state_mapped_unsw, len(unsw))} |",
        f"| top unmapped CIC values | {top_unmapped(state_values, CLEAR_STATES)} |",
        f"| top unmapped UNSW values | {top_unmapped(unsw_state, CLEAR_STATES)} |",
        "",
        "## D. Feasibility verdict",
        "",
        "**Low overlap:** one or more field has <70% coverage on either side, or the semantic mapping requires reconstruction of a vocabulary not present in one dataset. Categorical expansion is unlikely to bridge the cross-dataset gap; Path C (combined-data training with domain adaptation) is the appropriate next step.",
        "",
        f"This verdict is justified by the absent CIC `Protocol` field, which yields 0.00% protocol coverage on both sides; service/port coverage is {100 * service_mapped_cic / len(sample):.2f}% CIC and {100 * service_mapped_unsw / len(unsw):.2f}% UNSW; and state coverage is {100 * state_mapped_cic / len(sample):.2f}% CIC and {100 * state_mapped_unsw / len(unsw):.2f}% UNSW.",
        "",
        "No proposed categorical v2 schema is specified because the protocol coverage is zero and the overall verdict is Low overlap. The existing numeric seven-feature schema remains the only directly available cross-dataset schema from these files.",
        "",
    ]
    lines += appendix_prior_unsw()
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"service fractions: {service_mapped_cic / len(sample):.9f}, {service_mapped_unsw / len(unsw):.9f}")
    print(f"state fractions: {state_mapped_cic / len(sample):.9f}, {state_mapped_unsw / len(unsw):.9f}")


if __name__ == "__main__":
    main()
