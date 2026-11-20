# Feature audit: corrected CIC source-schema harmonization

> **Corrected audit.** The prior version read `data/raw/cic_ids2017_sample.parquet`, which `prepare_data.py` produced with an 8-column filter. This version reads the CIC source schema directly without column filtering.
> Read-only with respect to `data/` and `models/`. Source: `bvsam/cic-ids-2017`, files under `machine_learning/`; UNSW side: `data/raw/unsw_nb15_temporal_train.parquet`.

## A. CIC-IDS2017 source schema

The source file selected by sorted order is `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet`. `HfFileSystem.glob` found `8` CIC parquet files. The first file has **79 columns** and `225,745` rows. The full source column list is below.

| # | Column | dtype | nunique |
|---:|---|---|---:|
| 1 | `Destination Port` | `int64` | 23,950 |
| 2 | `Flow Duration` | `int64` | 187,752 |
| 3 | `Total Fwd Packets` | `int64` | 297 |
| 4 | `Total Backward Packets` | `int64` | 367 |
| 5 | `Total Length of Fwd Packets` | `int64` | 3,831 |
| 6 | `Total Length of Bwd Packets` | `int64` | 6,760 |
| 7 | `Fwd Packet Length Max` | `int64` | 1,891 |
| 8 | `Fwd Packet Length Min` | `int64` | 151 |
| 9 | `Fwd Packet Length Mean` | `float64` | 7,401 |
| 10 | `Fwd Packet Length Std` | `float64` | 9,555 |
| 11 | `Bwd Packet Length Max` | `int64` | 1,945 |
| 12 | `Bwd Packet Length Min` | `int64` | 343 |
| 13 | `Bwd Packet Length Mean` | `float64` | 8,655 |
| 14 | `Bwd Packet Length Std` | `float64` | 9,650 |
| 15 | `Flow Bytes/s` | `float64` | 202,294 |
| 16 | `Flow Packets/s` | `float64` | 194,094 |
| 17 | `Flow IAT Mean` | `float64` | 193,666 |
| 18 | `Flow IAT Std` | `float64` | 159,622 |
| 19 | `Flow IAT Max` | `int64` | 139,745 |
| 20 | `Flow IAT Min` | `int64` | 11,093 |
| 21 | `Fwd IAT Total` | `int64` | 78,049 |
| 22 | `Fwd IAT Mean` | `float64` | 95,095 |
| 23 | `Fwd IAT Std` | `float64` | 91,184 |
| 24 | `Fwd IAT Max` | `int64` | 77,978 |
| 25 | `Fwd IAT Min` | `int64` | 8,820 |
| 26 | `Bwd IAT Total` | `int64` | 101,942 |
| 27 | `Bwd IAT Mean` | `float64` | 117,311 |
| 28 | `Bwd IAT Std` | `float64` | 113,859 |
| 29 | `Bwd IAT Max` | `int64` | 101,379 |
| 30 | `Bwd IAT Min` | `int64` | 3,787 |
| 31 | `Fwd PSH Flags` | `int64` | 2 |
| 32 | `Bwd PSH Flags` | `int64` | 1 |
| 33 | `Fwd URG Flags` | `int64` | 1 |
| 34 | `Bwd URG Flags` | `int64` | 1 |
| 35 | `Fwd Header Length` | `int64` | 714 |
| 36 | `Bwd Header Length` | `int64` | 806 |
| 37 | `Fwd Packets/s` | `float64` | 192,230 |
| 38 | `Bwd Packets/s` | `float64` | 144,444 |
| 39 | `Min Packet Length` | `int64` | 109 |
| 40 | `Max Packet Length` | `int64` | 2,352 |
| 41 | `Packet Length Mean` | `float64` | 11,680 |
| 42 | `Packet Length Std` | `float64` | 13,502 |
| 43 | `Packet Length Variance` | `float64` | 13,502 |
| 44 | `FIN Flag Count` | `int64` | 2 |
| 45 | `SYN Flag Count` | `int64` | 2 |
| 46 | `RST Flag Count` | `int64` | 2 |
| 47 | `PSH Flag Count` | `int64` | 2 |
| 48 | `ACK Flag Count` | `int64` | 2 |
| 49 | `URG Flag Count` | `int64` | 2 |
| 50 | `CWE Flag Count` | `int64` | 1 |
| 51 | `ECE Flag Count` | `int64` | 2 |
| 52 | `Down/Up Ratio` | `int64` | 8 |
| 53 | `Average Packet Size` | `float64` | 11,270 |
| 54 | `Avg Fwd Segment Size` | `float64` | 7,401 |
| 55 | `Avg Bwd Segment Size` | `float64` | 8,655 |
| 56 | `Fwd Header Length_duplicated_0` | `int64` | 714 |
| 57 | `Fwd Avg Bytes/Bulk` | `int64` | 1 |
| 58 | `Fwd Avg Packets/Bulk` | `int64` | 1 |
| 59 | `Fwd Avg Bulk Rate` | `int64` | 1 |
| 60 | `Bwd Avg Bytes/Bulk` | `int64` | 1 |
| 61 | `Bwd Avg Packets/Bulk` | `int64` | 1 |
| 62 | `Bwd Avg Bulk Rate` | `int64` | 1 |
| 63 | `Subflow Fwd Packets` | `int64` | 297 |
| 64 | `Subflow Fwd Bytes` | `int64` | 3,831 |
| 65 | `Subflow Bwd Packets` | `int64` | 367 |
| 66 | `Subflow Bwd Bytes` | `int64` | 6,760 |
| 67 | `Init_Win_bytes_forward` | `int64` | 1,804 |
| 68 | `Init_Win_bytes_backward` | `int64` | 1,922 |
| 69 | `act_data_pkt_fwd` | `int64` | 234 |
| 70 | `min_seg_size_forward` | `int64` | 8 |
| 71 | `Active Mean` | `float64` | 40,409 |
| 72 | `Active Std` | `float64` | 5,669 |
| 73 | `Active Max` | `int64` | 40,313 |
| 74 | `Active Min` | `int64` | 38,393 |
| 75 | `Idle Mean` | `float64` | 35,285 |
| 76 | `Idle Std` | `float64` | 5,857 |
| 77 | `Idle Max` | `int64` | 33,002 |
| 78 | `Idle Min` | `int64` | 48,018 |
| 79 | `Label` | `str` | 2 |

### A.4 Requested field presence

| Semantic field | Requested name | Resolved source column | dtype |
|---|---|---|---|
| Protocol | `Protocol` | **ABSENT** | — |
| Destination port | `Destination Port` | `Destination Port` | `int64` |
| Source port | `Source Port` | **ABSENT** | — |
| TCP flag: SYN | `SYN Flag Count` | `SYN Flag Count` | `int64` |
| TCP flag: FIN | `FIN Flag Count` | `FIN Flag Count` | `int64` |
| TCP flag: RST | `RST Flag Count` | `RST Flag Count` | `int64` |
| TCP flag: PSH | `PSH Flag Count` | `PSH Flag Count` | `int64` |
| TCP flag: ACK | `ACK Flag Count` | `ACK Flag Count` | `int64` |
| TCP flag: URG | `URG Flag Count` | `URG Flag Count` | `int64` |
| Byte rate: Flow Bytes/s | `Flow Bytes/s` | `Flow Bytes/s` | `float64` |
| Byte rate: Flow Packets/s | `Flow Packets/s` | `Flow Packets/s` | `float64` |
| Timing: Flow IAT Mean | `Flow IAT Mean` | `Flow IAT Mean` | `float64` |
| Timing: Flow IAT Std | `Flow IAT Std` | `Flow IAT Std` | `float64` |
| Timing: Active Mean | `Active Mean` | `Active Mean` | `float64` |
| Timing: Idle Mean | `Idle Mean` | `Idle Mean` | `float64` |
| Header: Fwd Header Length | `Fwd Header Length` | `Fwd Header Length` | `int64` |
| Header: Bwd Header Length | `Bwd Header Length` | `Bwd Header Length` | `int64` |
| Header: Min Packet Length | `Min Packet Length` | `Min Packet Length` | `int64` |
| Header: Max Packet Length | `Max Packet Length` | `Max Packet Length` | `int64` |

`Protocol` and `Source Port` are absent from the source schema. Destination port, all six requested TCP flag counts, both requested rate fields, all four timing fields, and all four requested header fields are present.

## B. CIC distributions

The distribution read used only the surviving requested columns plus `Label`, then sampled `100,000` rows with `random_state=42` from the first source file.

### Protocol

`Protocol` is absent from the source schema, so no CIC protocol distribution can be computed. No integer IANA mapping is applicable.

### Destination port

Top 20 `Destination Port` values in the bounded sample: `80` (60,625), `53` (14,102), `443` (6,024), `8080` (236), `22` (155), `123` (147), `137` (117), `389` (111), `88` (83), `21` (77), `465` (61), `139` (52), `3268` (40), `0` (26), `138` (23), `445` (19), `5353` (9), `135` (9), `49666` (6), `58406` (6).

### Derived coarse state

Exact deterministic rule, applied in this order: (1) `CON` if `SYN Flag Count > 0` and `ACK Flag Count == 0`; (2) `INT` if `ACK Flag Count > 0` and `FIN Flag Count == 0` and `RST Flag Count == 0`; (3) `FIN` if `FIN Flag Count > 0`; (4) `RST` if `RST Flag Count > 0`; (5) `UNKNOWN` otherwise. Overlapping rows therefore use the first matching rule.

Derived state distribution: `INT` (50,485), `UNKNOWN` (49,212), `FIN` (287), `RST` (16). UNKNOWN fraction: 0.492120 (49.21%).

## C. Three-way intersection with UNSW-NB15

### C.1 Protocol

CIC has no `Protocol` column, so its canonical protocol vocabulary is empty. The UNSW vocabulary is compared against that empty set; no IANA integer mapping is needed on the CIC side.

| Metric | Value |
|---|---:|
| fraction_mapped_cic | 0.000000 (0.00%) |
| fraction_mapped_unsw | 0.000000 (0.00%) |
| top unmapped CIC values | `<Protocol column absent>` (100,000 rows) |
| top unmapped UNSW values | `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), `sctp` (1,150), `any` (300), `gre` (225), `sun-nd` (201), `swipe` (201) |

### C.2 Service/port

Fixed port-to-service map: 20/21→`ftp`, 22→`ssh`, 23→`telnet`, 25→`smtp`, 53→`dns`, 67/68→`dhcp`, 80→`http`, 110→`pop3`, 143→`imap`, 161→`snmp`, 443→`ssl`, 194→`irc`, 1812→`radius`; ports below 1024 not otherwise mapped→`system`; ports ≥1024 not otherwise mapped→`ephemeral`.

Derived CIC service distribution: `http` (60,625), `ephemeral` (18,367), `dns` (14,102), `ssl` (6,024), `system` (650), `ssh` (155), `ftp` (77).

| Metric | Value |
|---|---:|
| fraction_mapped_cic | 0.809830 (80.98%) |
| fraction_mapped_unsw | 0.403807 (40.38%) |
| top unmapped CIC values | `ephemeral` (18,367), `system` (650) |
| top unmapped UNSW values | `-` (94,168), `smtp` (5,058), `ftp-data` (3,995), `pop3` (1,105), `dhcp` (94), `snmp` (80), `irc` (25), `radius` (12) |

### C.3 State

Only clear equivalences are used: `CON`↔`CON`, `INT`↔`INT`, `FIN`↔`FIN`, and `RST`↔`RST`. `UNKNOWN` is not mapped, and UNSW `ECO`, `PAR`, `URN`, `no`, and `REQ` are not mapped.

| Metric | Value |
|---|---:|
| fraction_mapped_cic | 0.507880 (50.79%) |
| fraction_mapped_unsw | 0.988559 (98.86%) |
| top unmapped CIC values | `UNKNOWN` (49,212) |
| top unmapped UNSW values | `REQ` (1,991), `ECO` (12), `PAR` (1), `URN` (1), `no` (1) |

## D. Feasibility verdict

**Low overlap:** one or more field has <70% coverage on either side, or the semantic mapping requires reconstruction of a vocabulary not present in one dataset. Categorical expansion is unlikely to bridge the cross-dataset gap; Path C (combined-data training with domain adaptation) is the appropriate next step.

This verdict is justified by the absent CIC `Protocol` field, which yields 0.00% protocol coverage on both sides; service/port coverage is 80.98% CIC and 40.38% UNSW; and state coverage is 50.79% CIC and 98.86% UNSW.

No proposed categorical v2 schema is specified because the protocol coverage is zero and the overall verdict is Low overlap. The existing numeric seven-feature schema remains the only directly available cross-dataset schema from these files.

## Appendix: prior (cache-only) audit

The following UNSW schema and categorical distributions are preserved verbatim from the prior cache-only audit. The prior CIC-side conclusions were superseded because that audit used the filtered CIC cache.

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

### UNSW-NB15 categorical columns

**`attack_cat`** — dtype `str`, nunique `10`.
Values and frequencies: `Normal` (56,000), `Generic` (40,000), `Exploits` (33,393), `Fuzzers` (18,184), `DoS` (12,264), `Reconnaissance` (10,491), `Analysis` (2,000), `Backdoor` (1,746), `Shellcode` (1,133), `Worms` (130).

**`proto`** — dtype `str`, nunique `133`.
Top 20 values: `tcp` (79,946), `udp` (63,283), `unas` (12,084), `arp` (2,859), `ospf` (2,595), `sctp` (1,150), `any` (300), `gre` (225), `sun-nd` (201), `swipe` (201), `mobile` (201), `pim` (201), `ipv6` (201), `rsvp` (200), `sep` (193), `ib` (101), `ddp` (100), `ipv6-frag` (100), `cftp` (100), `wsn` (100). Total nunique: `133`.

**`service`** — dtype `str`, nunique `13`.
Values and frequencies: `-` (94,168), `dns` (47,294), `http` (18,724), `smtp` (5,058), `ftp-data` (3,995), `ftp` (3,428), `ssh` (1,302), `pop3` (1,105), `dhcp` (94), `snmp` (80), `ssl` (56), `irc` (25), `radius` (12).

**`state`** — dtype `str`, nunique `9`.
Values and frequencies: `INT` (82,275), `FIN` (77,825), `CON` (13,152), `REQ` (1,991), `RST` (83), `ECO` (12), `PAR` (1), `URN` (1), `no` (1).
