# Feature audit: cross-dataset categorical harmonization

> Read-only audit of the cached raw parquet files. No models, JSON reports, or source pipeline files were modified.
> Provenance: `data/raw/cic_ids2017_sample.parquet` and `data/raw/unsw_nb15_temporal_train.parquet`; dataset identifiers in `data/processed/split_manifest.json` are `bvsam/cic-ids-2017` and `lacg030175/UNSW-NB15` (config `temporal`).

## Raw schema inventory

### CIC-IDS2017 (100,000 rows)

| Column | dtype | nunique |
|---|---|---:|
| `Flow Duration` | `int64` | 53,932 |
| `Total Fwd Packets` | `int64` | 341 |
| `Total Backward Packets` | `int64` | 410 |
| `Total Length of Fwd Packets` | `int64` | 4,352 |
| `Total Length of Bwd Packets` | `int64` | 8,418 |
| `Fwd Packet Length Mean` | `float64` | 10,427 |
| `Bwd Packet Length Mean` | `float64` | 11,757 |
| `Label` | `str` | 13 |
| `source_file` | `str` | 8 |

### UNSW-NB15 (175,341 rows)

| Column | dtype | nunique |
|---|---|---:|
| `ackdat` | `float64` | 37,708 |
| `attack_cat` | `str` | 10 |
| `ct_dst_ltm` | `int64` | 50 |
| `ct_dst_sport_ltm` | `int64` | 32 |
| `ct_dst_src_ltm` | `int64` | 54 |
| `ct_flw_http_mthd` | `int64` | 11 |
| `ct_ftp_cmd` | `int64` | 4 |
| `ct_src_dport_ltm` | `int64` | 47 |
| `ct_src_ltm` | `int64` | 50 |
| `ct_srv_dst` | `int64` | 52 |
| `ct_srv_src` | `int64` | 52 |
| `ct_state_ttl` | `int64` | 5 |
| `dbytes` | `int64` | 6,660 |
| `Dintpkt` | `float64` | 74,245 |
| `djit` | `float64` | 76,831 |
| `dload` | `float64` | 77,474 |
| `dloss` | `int64` | 370 |
| `dmeansz` | `int64` | 1,328 |
| `Dpkts` | `int64` | 443 |
| `dtcpb` | `int64` | 75,089 |
| `dttl` | `int64` | 6 |
| `dur` | `float64` | 74,039 |
| `dwin` | `int64` | 7 |
| `is_ftp_login` | `int64` | 4 |
| `is_sm_ips_ports` | `int64` | 2 |
| `label` | `int64` | 2 |
| `proto` | `str` | 133 |
| `rate` | `float64` | 76,991 |
| `response_body_len` | `int64` | 2,386 |
| `sbytes` | `int64` | 7,214 |
| `service` | `str` | 13 |
| `Sintpkt` | `float64` | 76,161 |
| `Sjit` | `float64` | 77,532 |
| `sload` | `float64` | 80,885 |
| `sloss` | `int64` | 409 |
| `smeansz` | `int64` | 1,357 |
| `Spkts` | `int64` | 480 |
| `state` | `str` | 9 |
| `stcpb` | `int64` | 75,265 |
| `sttl` | `int64` | 11 |
| `swin` | `int64` | 13 |
| `synack` | `float64` | 40,142 |
| `tcprtt` | `float64` | 43,319 |
| `trans_depth` | `int64` | 11 |

### Categorical and string columns

### CIC-IDS2017 categorical columns

**`Label`** — dtype `str`, nunique `13`.
Values and frequencies: `BENIGN` (80,263), `DoS Hulk` (8,239), `PortScan` (5,632), `DDoS` (4,456), `DoS GoldenEye` (359), `FTP-Patator` (290), `DoS slowloris` (216), `SSH-Patator` (203), `DoS Slowhttptest` (199), `Bot` (69), `Web Attack � Brute Force` (46), `Web Attack � XSS` (26), `Heartbleed` (2).

**`source_file`** — dtype `str`, nunique `8`.
Values and frequencies: `Wednesday-workingHours.pcap_ISCX.csv.parquet` (24,620), `Monday-WorkingHours.pcap_ISCX.csv.parquet` (18,642), `Tuesday-WorkingHours.pcap_ISCX.csv.parquet` (15,864), `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet` (10,135), `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet` (10,079), `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet` (7,867), `Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet` (6,861), `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet` (5,932).

### UNSW-NB15 categorical columns

**`attack_cat`** — dtype `str`, nunique `10`.
Values and frequencies: `Normal` (56,000), `Generic` (40,000), `Exploits` (33,393), `Fuzzers` (18,184), `DoS` (12,264), `Reconnaissance` (10,491), `Analysis` (2,000), `Backdoor` (1,746), `Shellcode` (1,133), `Worms` (130).

**`proto`** — dtype `str`, nunique `133`.
Top 20 values: `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), `sctp` (1,150), `any` (300), `gre` (225), `sun-nd` (201), `swipe` (201), `mobile` (201), `pim` (201), `ipv6` (201), `rsvp` (200), `sep` (193), `ib` (101), `ddp` (100), `ipv6-frag` (100), `cftp` (100), `wsn` (100). Total nunique: `133`.

**`service`** — dtype `str`, nunique `13`.
Values and frequencies: `-` (94,168), `dns` (47,294), `http` (18,724), `smtp` (5,058), `ftp-data` (3,995), `ftp` (3,428), `ssh` (1,302), `pop3` (1,105), `dhcp` (94), `snmp` (80), `ssl` (56), `irc` (25), `radius` (12).

**`state`** — dtype `str`, nunique `9`.
Values and frequencies: `INT` (82,275), `FIN` (77,825), `CON` (13,152), `REQ` (1,991), `RST` (83), `ECO` (12), `PAR` (1), `URN` (1), `no` (1).

## Protocol harmonization

| Dataset | Raw column(s) | dtype | Values / distribution |
|---|---|---|---|
| CIC-IDS2017 | None in cached schema | — | No protocol field is present; the cache contains only seven numeric flow features, `Label`, and `source_file`. |
| UNSW-NB15 | `proto` | `str` | 133 values; top values are `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), followed by lower-frequency protocol labels. |

There is no CIC protocol vocabulary in the cached parquet, so the protocol intersection is empty; values such as `tcp`, `udp`, and `icmp` cannot be verified as shared from this cache. The fraction mapped to a shared value is 0.000000 (0.00%) for CIC and 0.000000 (0.00%) for UNSW under an evidence-only mapping. The protocol fields are **not harmonizable from the cached files** because one side has no protocol column.

## Service/port harmonization

| Dataset | Raw column(s) | dtype | Values / distribution |
|---|---|---|---|
| CIC-IDS2017 | None in cached schema; no `Destination Port` | — | No port field is present, so no CIC port frequency table or port-to-service resolution can be derived. |
| UNSW-NB15 | `service` | `str` | Full set and frequencies: `-` (94,168), `dns` (47,294), `http` (18,724), `smtp` (5,058), `ftp-data` (3,995), `ftp` (3,428), `ssh` (1,302), `pop3` (1,105), `dhcp` (94), `snmp` (80), `ssl` (56), `irc` (25), `radius` (12). |

No UNSW service label can be mapped to a CIC port that appears in this CIC sample because the CIC destination-port field is absent. Therefore, the requested examples (`http` ↔ 80, `ftp` ↔ 21, `ssh` ↔ 22) are standard semantic correspondences, not observed CIC-sample intersections. Fraction of UNSW rows mapped to an observed CIC port is 0.000000 (0.00%); fraction of CIC rows mapped in the reverse direction is 0.000000 (0.00%). Port-to-service resolution would require reconstructing the CIC destination-port vocabulary from a richer CIC raw export; that vocabulary is not present here. The service/port fields are **not harmonizable from these cached files**.

## State harmonization

| Dataset | Raw column(s) | dtype | Values / distribution / derivation |
|---|---|---|---|
| CIC-IDS2017 | None; no single state column and no TCP flag-count columns | — | The cached schema has no `SYN Flag Count`, `FIN Flag Count`, `RST Flag Count`, `PSH Flag Count`, `ACK Flag Count`, or `URG Flag Count`; no coarse state can be derived. |
| UNSW-NB15 | `state` | `str` | Full set and frequencies: `INT` (82,275), `FIN` (77,825), `CON` (13,152), `REQ` (1,991), `RST` (83), `ECO` (12), `PAR` (1), `URN` (1), `no` (1). |

A shared coarse state vocabulary cannot be derived deterministically because CIC has neither a state label nor the flag counts needed for derivation. Consequently, no `INT`/mid-flow, `FIN`/close, or `RST`/reset equivalence can be validated. Fraction bucketed into a shared coarse vocabulary is 0.000000 (0.00%) for CIC and 0.000000 (0.00%) for UNSW. The state fields are **not harmonizable from these cached files**; a richer CIC export would be required, and any flag-to-state bucketing would need an explicit deterministic rule.

## Derived numeric candidates

The CIC cache has exactly seven numeric columns, all of which are already represented by the seven-feature schema after renaming/harmonization. Therefore, there are no additional numeric columns present in both cached datasets that can be added without a richer CIC export.

| Candidate semantic feature | CIC field in cache | UNSW field(s) | Units/semantics | Cost |
|---|---|---|---|---|
| Existing flow duration | `Flow Duration` | `dur` | Comparable after unit conversion used by the existing harmonizer; already in the 7-feature schema. | Already implemented |
| Existing packet counts | `Total Fwd Packets`, `Total Backward Packets` | `Spkts`, `Dpkts` | Directional packet counts; already in the 7-feature schema. | Already implemented |
| Existing byte counts | `Total Length of Fwd Packets`, `Total Length of Bwd Packets` | `sbytes`, `dbytes` | Directional byte counts; already in the 7-feature schema. | Already implemented |
| Existing mean packet sizes | `Fwd Packet Length Mean`, `Bwd Packet Length Mean` | `smeansz`, `dmeansz` | Directional mean packet sizes; already in the 7-feature schema. | Already implemented |
| Bidirectional byte rate | Not present (`Flow Bytes/s` absent) | `rate`, `sload`, `dload` | Candidate semantics differ and the CIC source field is absent. | Requires domain mapping |
| Header length | Not present | No direct header-length field identified in this cache | No CIC counterpart. | Requires domain mapping |
| TTL | Not present | `sttl`, `dttl` | No direct CIC counterpart. | Requires domain mapping |
| TCP timing / handshake | Not present (`tcprtt`, `synack` absent) | `tcprtt`, `synack`, `ackdat` | No CIC counterpart. | Requires domain mapping |

## Unknown fraction summary

| Field | CIC mapped % | UNSW mapped % | CIC top unmapped | UNSW top unmapped |
|---|---:|---:|---|---|
| protocol | 0.00% (100,000 unmapped) | 0.00% (175,341 unmapped) | `<protocol column absent>` (100,000) | `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), `sctp` (1,150), `any` (300), `gre` (225), `sun-nd` (201), `swipe` (201) |
| service | 0.00% (100,000 unmapped) | 0.00% (175,341 unmapped) | `<Destination Port column absent>` (100,000) | `-` (94,168), `dns` (47,294), `http` (18,724), `smtp` (5,058), `ftp-data` (3,995), `ftp` (3,428), `ssh` (1,302), `pop3` (1,105), `dhcp` (94), `snmp` (80) |
| state | 0.00% (100,000 unmapped) | 0.00% (175,341 unmapped) | `<state/flag columns absent>` (100,000) | `INT` (82,275), `FIN` (77,825), `CON` (13,152), `REQ` (1,991), `RST` (83), `ECO` (12), `PAR` (1), `URN` (1), `no` (1) |

The UNSW unmapped counts above use an empty shared vocabulary forced by the absent CIC source fields; they do not claim that the UNSW labels are intrinsically unknown. They quantify what this cached CIC sample can support.

## Feasibility verdict

**Low overlap:** one or more fields has <70% coverage on either side, or the semantic mapping requires reconstruction of a vocabulary not present in one dataset. Categorical expansion is unlikely to bridge the gap; Path C (combined-data training with domain adaptation) is the appropriate next step.

The verdict is Low overlap because protocol, service/port, and state all have 0.00% observed shared-vocabulary coverage on both sides in the cached evidence: CIC lacks all three source field families, while UNSW coverage cannot be validated against CIC values.

## Proposed v2 schema

No proposed categorical v2 schema is specified because the required CIC source fields are absent and the verdict is Low overlap. Adding `protocol_cat`, `service_cat`, or `state_cat` would require acquiring a richer CIC raw export and defining auditable mappings first.
