"""
BoT-IoT Network Traffic Dataset Loader
=======================================

Supports two modes selected via the `mode` parameter:

  mode='full'  (default)
    Loads the full 35-column BoT-IoT CSV files from `data_dir`
    (e.g. "BoT-IoT/").  Uses 21 features: 18 numeric + 3 label-encoded
    categorical (proto, flgs, state).  Temporal features (pkts, spkts,
    sbytes, rate, dur, ...) are present → TCN (seq_len > 1) is justified.

    File selection strategy
    -----------------------
    The 74 CSV files are category-segregated:
      Reconnaissance + Normal : data_1, data_2
      DoS                     : ~data_10 – data_35
      DDoS                    : ~data_36 – data_74
    The loader scans every file's category column (fast, first 500 rows)
    to build a file-to-category map, then loads:
      • ALL files that contain Reconnaissance or Normal
      • `dos_files`  (default 2) files from the DoS group
      • `ddos_files` (default 2) files from the DDoS group
    After undersampling to max_samples_per_majority the final training
    set is ~10 k rows regardless of how many files are read.

  mode='10best'  (legacy)
    Loads the pre-selected 10-best-features CSV (semicolon-separated)
    from `data_path`.  MLP encoder (seq_len=1) is appropriate here since
    features are per-flow aggregated statistics (mean, stddev, min, max…).

Category mapping (passed via attack_types dict):
  Normal         → 0   (known; ~1 200 rows total, kept in full)
  DDoS           → 1   (known; undersampled to max_samples_per_majority)
  DoS            → 2   (known; undersampled to max_samples_per_majority)
  Reconnaissance → 3   (zero-day; ALL rows go to test set only)

Full-mode feature columns (21):
  Numeric  (18): pkts, bytes, seq, dur, mean, stddev, sum, min, max,
                 spkts, dpkts, sbytes, dbytes, rate, srate, drate,
                 sport, dport
  Encoded   (3): proto, flgs, state  (LabelEncoder → int → float)

Reference:
  Koroniotis et al., "Towards the Development of Realistic Botnet Dataset
  in the Internet of Things for Network Forensic Analytics: Bot-IoT dataset",
  Future Generation Computer Systems, 2019.
"""

import logging
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)

# ── Feature configuration (full mode) ────────────────────────────────────────

_NUMERIC_COLS = [
    'pkts', 'bytes', 'seq', 'dur', 'mean', 'stddev', 'sum', 'min', 'max',
    'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'srate', 'drate',
    'sport', 'dport',
]

_CATEGORICAL_COLS = ['proto', 'flgs', 'state']

# Columns to drop (identifiers, timestamps, all-NaN, labels)
_DROP_COLS = {
    'pkSeqID', 'stime', 'ltime',
    'saddr', 'daddr',
    'smac', 'dmac', 'soui', 'doui', 'sco', 'dco',
    'attack', 'subcategory',
    'subcategory ',   # trailing-space variant in some files
}

# ── Legacy 10-best feature columns ────────────────────────────────────────────
_FEATURE_COLS_10BEST = [
    'seq', 'stddev', 'N_IN_Conn_P_SrcIP', 'min', 'state_number',
    'mean', 'N_IN_Conn_P_DstIP', 'drate', 'srate', 'max',
]


# ─── Public entry point ───────────────────────────────────────────────────────

def load_botiot_data(
    attack_types:             dict,
    sequence_length:          int,
    stride:                   int,
    # Full-mode arguments
    data_dir:                 str   = None,
    dos_files:                int   = 2,
    ddos_files:               int   = 2,
    # Legacy 10-best arguments
    data_path:                str   = None,
    # Shared arguments
    test_size:                float = 0.20,
    seed:                     int   = 42,
    max_samples_per_majority: int   = 5000,
    max_zeroday_samples:      int   = 5000,
    zero_day_labels:          set   = None,
    mode:                     str   = 'full',
):
    """
    Unified BoT-IoT loader.

    Parameters
    ----------
    attack_types             : dict mapping category string → int label.
                               Map to None to drop a category.
    sequence_length          : sliding-window length (seq_len=1 → MLP,
                               seq_len>1 → TCN).
    stride                   : sliding-window stride.
    data_dir                 : path to directory containing data_1.csv …
                               data_74.csv  (required for mode='full').
    dos_files                : number of DoS-category files to load
                               (default 2; each has ~200 k rows).
    ddos_files               : number of DDoS-category files to load
                               (default 2; each has ~200 k rows).
    data_path                : path to UNSW_2018_IoT_Botnet_Final_10_Best.csv
                               (required for mode='10best').
    test_size                : fraction reserved for test (default 0.20).
    seed                     : RNG seed.
    max_samples_per_majority : cap applied to known majority classes before
                               splitting (default 5 000).
    zero_day_labels          : set of int labels for zero-day classes.
                               All rows → test set; never undersampled.
    mode                     : 'full' (21 features, TCN-ready) or
                               '10best' (10 pre-selected features, MLP).

    Returns
    -------
    X_train, y_train, X_test, y_test : torch tensors
    input_dim                         : int
    """
    if zero_day_labels is None:
        zero_day_labels = set()
    else:
        zero_day_labels = set(zero_day_labels)

    if mode == 'full':
        if data_dir is None:
            raise ValueError("mode='full' requires data_dir to be set.")
        return _load_full(
            data_dir, attack_types, sequence_length, stride,
            test_size, seed, max_samples_per_majority, max_zeroday_samples,
            zero_day_labels, dos_files, ddos_files,
        )
    elif mode == '10best':
        if data_path is None:
            raise ValueError("mode='10best' requires data_path to be set.")
        return _load_10best(
            data_path, attack_types, sequence_length, stride,
            test_size, seed, max_samples_per_majority, max_zeroday_samples,
            zero_day_labels,
        )
    else:
        raise ValueError(f"Unknown mode='{mode}'. Use 'full' or '10best'.")


# ─── Full-feature loader (21 features) ───────────────────────────────────────

def _natural_key(s):
    """Natural sort key so data_2 < data_10."""
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r'(\d+)', s)]


def _scan_file_categories(fpath, nrows=500):
    """Return set of category strings found in first nrows of fpath."""
    try:
        df = pd.read_csv(fpath, usecols=['category'], nrows=nrows,
                         low_memory=False)
        return set(df['category'].dropna().unique())
    except Exception:
        return set()


def _load_full(
    data_dir, attack_types, sequence_length, stride,
    test_size, seed, max_samples_per_majority, max_zeroday_samples,
    zero_day_labels, dos_files, ddos_files,
):
    # ── 1. Discover CSV files ─────────────────────────────────────────────────
    pattern = os.path.join(data_dir, 'data_*.csv')
    all_files = sorted(
        [f for f in __import__('glob').glob(pattern)
         if os.path.basename(f) != 'data_names.csv'],
        key=lambda x: _natural_key(os.path.basename(x)),
    )
    if not all_files:
        raise FileNotFoundError(
            f"No data_*.csv files found in '{data_dir}'. "
            f"Check that data_dir points to the BoT-IoT full dataset directory."
        )
    logger.info(f"  Found {len(all_files)} CSV files in '{data_dir}'")

    # ── 2. Scan categories (fast — first 500 rows per file) ───────────────────
    logger.info("  Scanning file categories ...")
    wanted_cats = {k for k, v in attack_types.items() if v is not None}
    zd_cats     = {k for k, v in attack_types.items()
                   if v is not None and v in zero_day_labels}

    # Build groups: minority/ZD files vs DoS vs DDoS
    minority_files, dos_group, ddos_group = [], [], []
    for fpath in all_files:
        cats = _scan_file_categories(fpath)
        cats &= wanted_cats          # only categories we care about
        if not cats:
            continue
        # Files with Reconnaissance or Normal are always fully loaded
        if cats & (zd_cats | {'Normal'}):
            minority_files.append(fpath)
        elif 'DoS' in cats:
            dos_group.append(fpath)
        elif 'DDoS' in cats:
            ddos_group.append(fpath)

    # nrows budget per file: read only enough to satisfy the per-class cap
    # (×3 safety margin for filtering overhead: category mismatch, Theft, etc.)
    _bulk_nrows  = max_samples_per_majority * 3   # for DoS / DDoS files
    _minor_nrows = (max_samples_per_majority + max_zeroday_samples) * 3

    # (file, nrows_limit) pairs — minority/ZD files need more rows since
    # Normal is sparse (~0.1% of rows) within those files.
    selected_files = (
        [(f, None) for f in minority_files]         # read fully — Normal sparse
        + [(f, _bulk_nrows) for f in dos_group[:dos_files]]
        + [(f, _bulk_nrows) for f in ddos_group[:ddos_files]]
    )
    logger.info(
        f"  Selected {len(selected_files)} files: "
        f"{len(minority_files)} minority/ZD (full), "
        f"{min(dos_files,  len(dos_group))} DoS  (nrows≤{_bulk_nrows:,}), "
        f"{min(ddos_files, len(ddos_group))} DDoS (nrows≤{_bulk_nrows:,})"
    )

    # ── 3. Load selected files with early stopping ────────────────────────────
    # Track how many rows we have per category so we stop reading once
    # every category is satisfied (avoids loading 1M rows for 5K samples).
    _CHUNK = 50_000   # rows per read iteration
    # Max rows needed per category before undersampling
    _cat_need = {}
    for cat, lbl in attack_types.items():
        if lbl is None:
            continue
        if lbl in zero_day_labels:
            _cat_need[cat] = max_zeroday_samples
        else:
            _cat_need[cat] = max_samples_per_majority

    chunks = []
    cat_counts: dict = {c: 0 for c in _cat_need}   # running totals

    for fpath, nrows in selected_files:
        fname = os.path.basename(fpath)
        if nrows is not None:
            # Bulk file: read fixed nrows in one shot (already small)
            try:
                df = pd.read_csv(fpath, nrows=nrows, low_memory=False)
                chunks.append(df)
                for cat in _cat_need:
                    cat_counts[cat] += (df['category'].str.strip() == cat).sum()
                logger.info(f"  Loaded {fname}: {len(df):,} rows")
            except Exception as e:
                logger.warning(f"  Skipping {fpath}: {e}")
        else:
            # Minority/ZD file: chunked read with early stopping.
            # Pre-scan once to know which categories live in this file,
            # then stop as soon as all of them are satisfied.
            file_cats = _scan_file_categories(fpath) & set(_cat_need.keys())
            file_rows, file_chunks = 0, []
            try:
                reader = pd.read_csv(fpath, chunksize=_CHUNK, low_memory=False)
                for chunk in reader:
                    file_chunks.append(chunk)
                    file_rows += len(chunk)
                    for cat in file_cats:
                        cat_counts[cat] += (chunk['category'].str.strip() == cat).sum()
                    if all(cat_counts[c] >= _cat_need[c] for c in file_cats):
                        break
                df = pd.concat(file_chunks, ignore_index=True)
                chunks.append(df)
                logger.info(
                    f"  Loaded {fname}: {file_rows:,} rows"
                    f" (early-stop; cats={file_cats})"
                )
            except Exception as e:
                logger.warning(f"  Skipping {fpath}: {e}")
    if not chunks:
        raise RuntimeError("No BoT-IoT files could be loaded.")
    df = pd.concat(chunks, ignore_index=True)
    logger.info(f"  Combined: {len(df):,} rows × {df.shape[1]} columns")

    # ── 4. Map category → int label ───────────────────────────────────────────
    # Strip trailing spaces from column names (some files have 'subcategory ')
    df.columns = df.columns.str.strip()
    df['y'] = df['category'].str.strip().map(attack_types)
    logger.info("  Category distribution (raw):")
    for cat, n in df['category'].str.strip().value_counts().items():
        lbl = attack_types.get(cat)
        tag = (' [zero-day]' if lbl in zero_day_labels else
               ' [DROP]'     if lbl is None             else '')
        logger.info(f"    {cat:20s}: {n:9,} → label {lbl}{tag}")

    df = df[df['y'].notna()].copy()
    df['y'] = df['y'].astype(int)

    # ── 5. Build feature matrix ───────────────────────────────────────────────
    # Numeric columns: coerce to float, fill NaN with 0
    num_cols = [c for c in _NUMERIC_COLS if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)

    # Categorical columns: LabelEncoder → int → float
    cat_cols = [c for c in _CATEGORICAL_COLS if c in df.columns]
    le = LabelEncoder()
    for c in cat_cols:
        df[c] = df[c].fillna('_missing_').astype(str)
        df[c] = le.fit_transform(df[c]).astype(np.float32)

    feat_cols = num_cols + cat_cols
    X_all = df[feat_cols].values.astype(np.float32)
    y_all = df['y'].values
    X_all = np.nan_to_num(X_all, nan=0.0)

    input_dim = X_all.shape[1]
    logger.info(
        f"  Feature matrix: {X_all.shape}  "
        f"(input_dim={input_dim}, {len(num_cols)} numeric + "
        f"{len(cat_cols)} encoded categorical)"
    )

    # ── 6. Undersample majority known classes ─────────────────────────────────
    rng = np.random.default_rng(seed)
    parts_idx = []
    for lbl in sorted(np.unique(y_all)):
        cls_idx = np.where(y_all == lbl)[0]
        n = len(cls_idx)
        if lbl in zero_day_labels:
            # Cap zero-day rows to keep inference manageable
            if n > max_zeroday_samples:
                chosen = rng.choice(cls_idx, size=max_zeroday_samples,
                                    replace=False)
                logger.info(
                    f"  Label {lbl} [zero-day]: capped {n:,} → {max_zeroday_samples:,}"
                )
            else:
                chosen = cls_idx
                logger.info(f"  Label {lbl} [zero-day]: kept all {n:,} rows")
        elif n > max_samples_per_majority:
            chosen = rng.choice(cls_idx, size=max_samples_per_majority,
                                replace=False)
            logger.info(f"  Label {lbl}: undersampled {n:,} → {max_samples_per_majority:,}")
        else:
            chosen = cls_idx
            logger.info(f"  Label {lbl}: kept all {n:,} rows")
        parts_idx.append(chosen)

    keep_idx = np.concatenate(parts_idx)
    X_all, y_all = X_all[keep_idx], y_all[keep_idx]

    # ── 7. Per-class train / test split ───────────────────────────────────────
    train_idx, test_idx = [], []
    for lbl in np.unique(y_all):
        cls_idx = np.where(y_all == lbl)[0]
        rng.shuffle(cls_idx)
        if lbl in zero_day_labels:
            test_idx.extend(cls_idx.tolist())
            logger.info(
                f"  Label {lbl} [zero-day]: all {len(cls_idx):,} rows → test"
            )
        else:
            split_pt = int(len(cls_idx) * (1.0 - test_size))
            train_idx.extend(cls_idx[:split_pt].tolist())
            test_idx.extend(cls_idx[split_pt:].tolist())
            logger.info(
                f"  Label {lbl}: {split_pt:,} train / "
                f"{len(cls_idx) - split_pt:,} test"
            )

    X_tr_raw = X_all[np.array(train_idx)]
    y_tr     = y_all[np.array(train_idx)]
    X_te_raw = X_all[np.array(test_idx)]
    y_te     = y_all[np.array(test_idx)]
    logger.info(f"  Split: train={len(y_tr):,}  test={len(y_te):,}")

    # ── 8. StandardScaler (fit on train only) ─────────────────────────────────
    scaler   = StandardScaler()
    X_tr_raw = scaler.fit_transform(X_tr_raw)
    X_te_raw = scaler.transform(X_te_raw)

    # ── 9. Per-class sliding-window sequences ─────────────────────────────────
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
        f"  Train: {X_train.shape} | "
        f"labels {dict(zip(*torch.unique(y_train, return_counts=True)))}"
    )
    logger.info(
        f"  Test : {X_test.shape} | "
        f"labels {dict(zip(*torch.unique(y_test, return_counts=True)))}"
    )
    return X_train, y_train, X_test, y_test, input_dim


# ─── Legacy 10-best loader ────────────────────────────────────────────────────

def _load_10best(
    data_path, attack_types, sequence_length, stride,
    test_size, seed, max_samples_per_majority, max_zeroday_samples,
    zero_day_labels,
):
    logger.info(f"  [10-best mode] Reading {data_path} ...")
    df = pd.read_csv(data_path, sep=';', low_memory=False)
    logger.info(f"  Loaded {len(df):,} rows × {df.shape[1]} columns")

    df['y'] = df['category'].str.strip().map(attack_types)
    logger.info("  Category distribution:")
    for cat, n in df['category'].str.strip().value_counts().items():
        lbl = attack_types.get(cat, 'UNMAPPED')
        tag = (' [zero-day]' if lbl in zero_day_labels else
               ' [DROP]'     if lbl is None             else '')
        logger.info(f"    {cat:20s}: {n:9,} → label {lbl}{tag}")

    before = len(df)
    df = df[df['y'].notna()].copy()
    dropped = before - len(df)
    if dropped:
        logger.info(f"  Dropped {dropped:,} rows (None-mapped categories).")
    df['y'] = df['y'].astype(int)

    # Undersample majority known classes and cap zero-day samples
    rng = np.random.default_rng(seed)
    parts = []
    for lbl in sorted(df['y'].unique()):
        subset = df[df['y'] == lbl]
        n = len(subset)
        if lbl in zero_day_labels:
            if n > max_zeroday_samples:
                subset = subset.sample(
                    n=max_zeroday_samples,
                    random_state=int(rng.integers(1 << 31)),
                )
                logger.info(f"  Label {lbl} [zero-day]: capped {n:,} → {max_zeroday_samples:,}")
            else:
                logger.info(f"  Label {lbl} [zero-day]: kept all {n:,} rows")
        elif n > max_samples_per_majority:
            subset = subset.sample(
                n=max_samples_per_majority,
                random_state=int(rng.integers(1 << 31)),
            )
            logger.info(f"  Label {lbl}: undersampled {n:,} → {max_samples_per_majority:,}")
        else:
            logger.info(f"  Label {lbl}: kept all {n:,} rows")
        parts.append(subset)
    df = pd.concat(parts, ignore_index=True)

    feat_cols = [c for c in _FEATURE_COLS_10BEST if c in df.columns]
    X_all = df[feat_cols].values.astype(np.float32)
    y_all = df['y'].values
    X_all = np.nan_to_num(X_all, nan=0.0)
    input_dim = X_all.shape[1]
    logger.info(f"  Feature matrix: {X_all.shape}  (input_dim={input_dim})")

    # Per-class train/test split
    train_idx, test_idx = [], []
    for lbl in np.unique(y_all):
        cls_idx = np.where(y_all == lbl)[0]
        rng.shuffle(cls_idx)
        if lbl in zero_day_labels:
            test_idx.extend(cls_idx.tolist())
        else:
            split_pt = int(len(cls_idx) * (1.0 - test_size))
            train_idx.extend(cls_idx[:split_pt].tolist())
            test_idx.extend(cls_idx[split_pt:].tolist())

    X_tr_raw, y_tr = X_all[np.array(train_idx)], y_all[np.array(train_idx)]
    X_te_raw, y_te = X_all[np.array(test_idx)],  y_all[np.array(test_idx)]

    scaler   = StandardScaler()
    X_tr_raw = scaler.fit_transform(X_tr_raw)
    X_te_raw = scaler.transform(X_te_raw)

    X_train, y_train = _make_sequences_per_class(
        X_tr_raw, y_tr, sequence_length, stride
    )
    X_test, y_test = _make_sequences_per_class(
        X_te_raw, y_te, sequence_length, stride
    )
    logger.info(f"  Train: {X_train.shape}")
    logger.info(f"  Test : {X_test.shape}")
    return X_train, y_train, X_test, y_test, input_dim


# ─── Shared helper ────────────────────────────────────────────────────────────

def _make_sequences_per_class(
    X_flat:  np.ndarray,
    y_flat:  np.ndarray,
    seq_len: int,
    stride:  int,
) -> tuple:
    """
    Build sliding-window sequences within each class independently.
    Guarantees zero cross-class contamination regardless of row ordering.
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
