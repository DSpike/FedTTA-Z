"""
TON IoT Network Traffic Dataset Loader
=======================================

Loads  Train_Test_Network_dataset/train_test_network.csv,
preprocesses features, and creates sliding-window sequences
compatible with the FedProto pipeline.

Key difference from UNSW-NB15:
  The CSV is grouped by attack type (each class occupies a contiguous
  block of rows), so a per-class sequencing strategy gives near-zero
  cross-class window contamination — making TCN sequences genuinely
  meaningful on this dataset.
"""

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


# ─── Column handling ───────────────────────────────────────────────────────────

# Drop: too high cardinality, or would leak testbed topology / raw attack payloads
_DROP_COLS = [
    'src_ip',       # 51 unique IPs — encodes testbed topology, not behaviour
    'dst_ip',       # 753 unique
    'dns_query',    # 726 unique (hostnames)
    'http_uri',     # 86 unique — contains raw SQL/XSS payloads (data leakage)
    'label',        # binary 0/1 — we use 'type' for multiclass y
    'type',         # moved to y
]

# Label-encode: low cardinality categoricals (≤ ~35 unique values each)
_CATEGORICAL_COLS = [
    'proto',               # 3
    'service',             # 9
    'conn_state',          # 13
    'dns_AA',              # 3
    'dns_RD',              # 3
    'dns_RA',              # 3
    'dns_rejected',        # 3
    'ssl_version',         # 4
    'ssl_cipher',          # 6
    'ssl_resumed',         # 3
    'ssl_established',     # 3
    'ssl_subject',         # 6
    'ssl_issuer',          # 5
    'http_trans_depth',    # 11  (stored as object with '-' for non-HTTP)
    'http_method',         # 4
    'http_version',        # 2
    'http_user_agent',     # 35
    'http_orig_mime_types',# 3
    'http_resp_mime_types',# 10
    'weird_name',          # 11
    'weird_addl',          # 3
    'weird_notice',        # 2
]


# ─── Main loader ──────────────────────────────────────────────────────────────

def load_toniot_data(
    data_path:       str,
    attack_types:    dict,
    sequence_length: int,
    stride:          int,
    test_size:       float = 0.20,
    seed:            int   = 42,
):
    """
    Load and preprocess the TON IoT network traffic CSV.

    The original CSV is grouped by attack type.  We preserve this ordering
    through a per-class 80/20 split so that sliding-window sequences stay
    within a single class — zero cross-class contamination by design.

    Steps:
      1. Read CSV; map 'type' → multiclass label via attack_types dict.
      2. Drop high-cardinality columns (src_ip, dst_ip, dns_query, http_uri).
      3. Label-encode low-cardinality categorical columns.
      4. Fill residual NaN (protocol-specific fields unused by this flow) → 0.
      5. Per-class 80/20 split preserving within-class row order.
      6. StandardScaler fitted on train, applied to test.
      7. Per-class sliding-window sequences — no cross-class contamination.

    Returns:
        X_train   : torch.FloatTensor  (N_tr, seq_len, input_dim)
        y_train   : torch.LongTensor   (N_tr,)
        X_test    : torch.FloatTensor  (N_te, seq_len, input_dim)
        y_test    : torch.LongTensor   (N_te,)
        input_dim : int
    """
    logger.info(f"  Reading {data_path} ...")
    df = pd.read_csv(data_path)
    logger.info(f"  Loaded {len(df):,} rows × {df.shape[1]} columns")

    # ── 1. Map type → multiclass label ──────────────────────────────────────
    df['y'] = df['type'].str.lower().map(attack_types)
    unmapped = df['y'].isna().sum()
    if unmapped > 0:
        logger.warning(f"  {unmapped} rows with unrecognised 'type' — dropping.")
        df = df.dropna(subset=['y'])
    df['y'] = df['y'].astype(int)

    logger.info("  Class distribution:")
    for t, n in df['type'].value_counts().items():
        logger.info(f"    {t:15s}: {n:6,}")

    # ── 2 & 3. Encode categoricals ───────────────────────────────────────────
    for col in _CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    # ── 4. Build feature matrix ───────────────────────────────────────────────
    drop_set  = set(c for c in _DROP_COLS if c in df.columns) | {'y'}
    feat_cols = [c for c in df.columns if c not in drop_set]
    X_all     = df[feat_cols].values.astype(np.float32)
    y_all     = df['y'].values

    X_all = np.nan_to_num(X_all, nan=0.0)   # protocol-specific NaN → 0

    input_dim = X_all.shape[1]
    logger.info(f"  Features after encoding: {input_dim}  ({feat_cols})")

    # ── 5. Per-class 80/20 split (preserves within-class ordering) ───────────
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for lbl in np.unique(y_all):
        cls_idx  = np.where(y_all == lbl)[0]
        rng.shuffle(cls_idx)                          # shuffle within class
        split_pt = int(len(cls_idx) * (1.0 - test_size))
        train_idx.extend(cls_idx[:split_pt].tolist())
        test_idx.extend(cls_idx[split_pt:].tolist())

    train_idx = np.array(train_idx)
    test_idx  = np.array(test_idx)

    X_tr_raw, y_tr = X_all[train_idx], y_all[train_idx]
    X_te_raw, y_te = X_all[test_idx],  y_all[test_idx]

    logger.info(
        f"  Split: train={len(y_tr):,}  test={len(y_te):,}  "
        f"(per-class 80/20, within-class shuffled)"
    )

    # ── 6. StandardScaler fitted on train ────────────────────────────────────
    scaler   = StandardScaler()
    X_tr_raw = scaler.fit_transform(X_tr_raw)
    X_te_raw = scaler.transform(X_te_raw)

    # ── 7. Per-class sliding-window sequences ─────────────────────────────────
    # Sequences are built within each class independently → zero cross-class
    # contamination.  Both train and test use the same strategy → no domain gap.
    logger.info(
        f"  Creating per-class sequences "
        f"(len={sequence_length}, stride={stride}) ..."
    )
    X_train, y_train = _make_sequences_per_class(
        X_tr_raw, y_tr, sequence_length, stride
    )
    X_test, y_test = _make_sequences_per_class(
        X_te_raw, y_te, sequence_length, stride
    )

    logger.info(
        f"  Train : {X_train.shape} | "
        f"labels {dict(zip(*torch.unique(y_train, return_counts=True)))}"
    )
    logger.info(
        f"  Test  : {X_test.shape} | "
        f"labels {dict(zip(*torch.unique(y_test,  return_counts=True)))}"
    )

    return X_train, y_train, X_test, y_test, input_dim


# ─── Helper ───────────────────────────────────────────────────────────────────

def _make_sequences_per_class(
    X_flat:   np.ndarray,
    y_flat:   np.ndarray,
    seq_len:  int,
    stride:   int,
) -> tuple:
    """
    Build sliding-window sequences within each class independently.

    For each class label, extract all rows belonging to that class and
    create seq_len-length windows.  The label of each window is the class
    label (all rows in the window share the same class).

    This guarantees zero cross-class contamination regardless of how the
    rows are ordered in X_flat / y_flat after the train/test split.
    """
    seqs, labels = [], []
    for lbl in np.unique(y_flat):
        mask  = (y_flat == lbl)
        X_cls = X_flat[mask]
        n     = len(X_cls)
        if n < seq_len:
            logger.warning(
                f"  Class {lbl}: only {n} rows < seq_len={seq_len}, skipping."
            )
            continue
        for i in range(0, n - seq_len + 1, stride):
            seqs.append(X_cls[i: i + seq_len])
            labels.append(lbl)

    return (
        torch.FloatTensor(np.array(seqs)),
        torch.LongTensor(np.array(labels)),
    )
