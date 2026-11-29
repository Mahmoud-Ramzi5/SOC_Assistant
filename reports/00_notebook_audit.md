# Notebook Audit — `UNSW_CIC_dataset_code.ipynb`

**Branch:** `feat/baseline-v1`  
**Scope:** Step 1 only. No data preparation, model training, evaluation, or harness changes were performed.

## A. Exact Hugging Face dataset identifiers

The notebook uses these exact dataset identifiers:

1. **CIC-IDS2017:** repository path `bvsam/cic-ids-2017`, accessed through `HfFileSystem` by globbing `datasets/bvsam/cic-ids-2017/machine_learning/*.parquet` and reading each file with `pd.read_parquet("hf://{path}", ...)`.
2. **UNSW-NB15:** dataset identifier `lacg030175/UNSW-NB15`, loaded with the configuration `temporal`.

Quoted from **cell 0**:

> Sources: [CIC-IDS2017 on Hugging Face](https://huggingface.co/datasets/bvsam/cic-ids-2017), [UNSW-NB15 on Hugging Face](https://huggingface.co/datasets/lacg030175/UNSW-NB15), [official UNSW-NB15 description](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

Quoted from **cell 3**:

```python
from datasets import load_dataset
from huggingface_hub import HfFileSystem
...
fs = HfFileSystem()
cic_files = sorted(fs.glob("datasets/bvsam/cic-ids-2017/machine_learning/*.parquet"))
...
part = pd.read_parquet(f"hf://{path}", columns=CIC_COLUMNS)
...
unsw_ds = load_dataset("lacg030175/UNSW-NB15", "temporal")
unsw_train_raw = unsw_ds["train"].to_pandas()
unsw_test_raw = unsw_ds["test"].to_pandas()
```

The recorded output of **cell 3** confirms the CIC source and UNSW split sizes:

```text
CIC source: Uniform random sample of 100,000 rows from all 8 day files (2,830,743 rows total); this is not the full CIC dataset.
CIC rows / columns: (100000, 9)
UNSW train rows / columns: (175341, 44)
UNSW test rows / columns: (82332, 44)
UNSW combined rows / columns: (257673, 44)
```

## B. Harmonization mapping to the seven model features

The notebook defines exactly these seven harmonized feature names in **cell 5**:

```python
FEATURES = [
    "flow_duration_seconds",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_mean_packet_bytes",
    "dst_mean_packet_bytes",
]
```

### CIC-IDS2017 mapping

Quoted from **cell 5**:

```python
# CIC-IDS2017's Flow Duration is measured in microseconds; convert it to seconds.
out["flow_duration_seconds"] = _numeric_series(_get_col(frame, ["Flow Duration"], "CIC-IDS2017")) / 1_000_000
out["src_packets"] = _numeric_series(_get_col(frame, ["Total Fwd Packets"], "CIC-IDS2017"))
out["dst_packets"] = _numeric_series(_get_col(frame, ["Total Backward Packets"], "CIC-IDS2017"))
out["src_bytes"] = _numeric_series(_get_col(frame, ["Total Length of Fwd Packets"], "CIC-IDS2017"))
out["dst_bytes"] = _numeric_series(_get_col(frame, ["Total Length of Bwd Packets"], "CIC-IDS2017"))
out["src_mean_packet_bytes"] = _numeric_series(_get_col(frame, ["Fwd Packet Length Mean"], "CIC-IDS2017"))
out["dst_mean_packet_bytes"] = _numeric_series(_get_col(frame, ["Bwd Packet Length Mean"], "CIC-IDS2017"))
```

The CIC raw columns explicitly requested in **cell 3** are:

```python
CIC_COLUMNS = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Label",
]
```

The CIC binary and retained label mappings in **cell 5** are:

```python
out["is_attack"] = (~raw_label.str.upper().eq("BENIGN")).astype("int8")
out["attack_category"] = raw_label.where(~raw_label.str.upper().eq("BENIGN"), "BENIGN")
out["dataset_source"] = "CIC-IDS2017"
out["original_label"] = raw_label.values
```

### UNSW-NB15 mapping

Quoted from **cell 5**:

```python
# UNSW dur is already in seconds.
out["flow_duration_seconds"] = _numeric_series(_get_col(frame, ["dur"], "UNSW-NB15"))
out["src_packets"] = _numeric_series(_get_col(frame, ["spkts"], "UNSW-NB15"))
out["dst_packets"] = _numeric_series(_get_col(frame, ["dpkts"], "UNSW-NB15"))
out["src_bytes"] = _numeric_series(_get_col(frame, ["sbytes"], "UNSW-NB15"))
out["dst_bytes"] = _numeric_series(_get_col(frame, ["dbytes"], "UNSW-NB15"))
out["src_mean_packet_bytes"] = _numeric_series(_get_col(frame, ["smean", "smeansz"], "UNSW-NB15"))
out["dst_mean_packet_bytes"] = _numeric_series(_get_col(frame, ["dmean", "dmeansz"], "UNSW-NB15"))
```

The UNSW label handling in **cell 5** is:

```python
raw_binary = _numeric_series(_get_col(frame, ["label"], "UNSW-NB15"))
...
raw_attack_category = _get_col(frame, ["attack_cat", "attack category"], "UNSW-NB15")
...
category = category.replace({"": "ATTACK_UNSPECIFIED", "-": "ATTACK_UNSPECIFIED", "Normal": "BENIGN", "normal": "BENIGN"})
category = category.where(raw_binary.eq(1), "BENIGN")
category = category.where(~(raw_binary.eq(1) & category.eq("BENIGN")), "ATTACK_UNSPECIFIED")
out["is_attack"] = raw_binary.values
out["attack_category"] = category.values
out["dataset_source"] = "UNSW-NB15"
out["original_label"] = raw_attack_category.fillna("").astype(str).values
```

The recorded output of **cell 3** lists the UNSW raw schema. It contains `attack_cat`, `label`, and the seven source fields used above, but no field whose name explicitly indicates a timestamp or capture order:

```text
['ackdat', 'attack_cat', 'ct_dst_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'ct_flw_http_mthd', 'ct_ftp_cmd', 'ct_src_dport_ltm', 'ct_src_ltm', 'ct_srv_dst', 'ct_srv_src', 'ct_state_ttl', 'dbytes', 'Dintpkt', 'djit', 'dload', 'dloss', 'dmeansz', 'Dpkts', 'dtcpb', 'dttl', 'dur', 'dwin', 'is_ftp_login', 'is_sm_ips_ports', 'label', 'proto', 'rate', 'response_body_len', 'sbytes', 'service', 'Sintpkt', 'Sjit', 'sload', 'sloss', 'smeansz', 'Spkts', 'state', 'stcpb', 'sttl', 'swin', 'synack', 'tcprtt', 'trans_depth']
```

## C. Timestamp or ordering columns

### What is explicitly present

For CIC, the notebook adds a provenance column named `source_file` after reading each day parquet file:

```python
part = pd.read_parquet(f"hf://{path}", columns=CIC_COLUMNS)
part["source_file"] = Path(path).name
```

The recorded CIC columns are:

```text
['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Mean', 'Bwd Packet Length Mean', 'Label', 'source_file']
```

However, the notebook samples the concatenated CIC rows uniformly at random and does not use `source_file` to order or split rows:

```python
cic_full = pd.concat(cic_parts, ignore_index=True)
cic_raw = cic_full.sample(n=min(CIC_SAMPLE_LIMIT, len(cic_full)), random_state=SEED).reset_index(drop=True)
```

For UNSW, the notebook loads a dataset configuration named `temporal` and preserves its returned `train` and `test` splits, but no explicit timestamp or ordering column is selected, parsed, sorted, or inspected in the notebook. The recorded raw column list above contains no obvious timestamp/order field.

### Open questions — not guessed

1. What source-level field or ordering rule does the Hugging Face `lacg030175/UNSW-NB15` configuration `temporal` use to construct its `train` and `test` partitions? The notebook does not expose that rule.
2. Is `source_file` for CIC intended to be a valid temporal proxy? The notebook uses it only as provenance and then randomly samples across all eight day files; it does not define an ordering or split based on it.
3. Should the next preparation step treat the UNSW `train`/`test` partition as an already-defined temporal split, or reconstruct an earliest-80%/latest-20% split from a field outside the notebook? The notebook does not provide enough information to choose between those interpretations without guessing.

## D. Original split parameters

The notebook’s preprocessing design is documented in **cell 19**:

```text
- UNSW-NB15: keep the official train/test partition loaded on Day 1 (`unsw_train_raw` / `unsw_test_raw`).
- CIC-IDS2017: the Hugging Face sample has no official split, so use a stratified 80/20 random split with `SEED`.
- The training parts of both datasets are combined for fitting. The test parts are combined for evaluation, and each dataset is also scored separately.
```

The implementation in **cell 21** sets:

```python
SEED = 42
...
cic_train, cic_test = train_test_split(
    cic_common, test_size=0.20, stratify=cic_common[TARGET], random_state=SEED,
)
...
# UNSW-NB15: keep the official train/test boundary.
unsw_train = harmonize_unsw(unsw_train_raw)
unsw_test = harmonize_unsw(unsw_test_raw)
train_df = pd.concat([cic_train, unsw_train], ignore_index=True)
test_df = pd.concat([cic_test, unsw_test], ignore_index=True)
```

The recorded output of **cell 21** gives the observed row counts:

```text
                        rows  attack_rows  attack_percent
dataset_source split                                      
CIC-IDS2017    train   80000        15790           19.74
UNSW-NB15      train  175341       119341           68.06
CIC-IDS2017    test    20000         3947           19.74
UNSW-NB15      test    82332        45332           55.06
```

The Day 2 manifest emitted by **cell 34** records the same strategy:

```python
"split": {
    "CIC-IDS2017": "stratified random 80/20 split of the notebook sample",
    "UNSW-NB15": "official temporal train/test partition",
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
},
```

## Audit conclusion and gate for Step 2

The notebook provides enough information to reproduce the seven-feature harmonization and the original split descriptions. It does **not** provide enough information to claim that an explicit timestamp/order column exists or to reconstruct the UNSW temporal boundary as earliest 80% versus latest 20% from a visible field. Step 2 should therefore not proceed until the UNSW temporal split interpretation is approved or clarified.
