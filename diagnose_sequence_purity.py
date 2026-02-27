"""
Diagnose sequence purity for the FedProto TCN sliding-window approach.

The sliding window labels each sequence by its LAST timestep only.
If flows are sorted by class in the CSV, most of the preceding 29 timesteps
will share the same class → highly pure.  If flows are interleaved, a
"Worms" sequence may contain 29 non-Worms rows → noisy embedding.

This script measures:
  1. Per-class purity: fraction of the 30 timesteps that match the label
  2. 'Pure' sequences: ALL 30 timesteps share the label
  3. 'LastOnly' sequences: ONLY the last timestep matches the label
  4. Class frequency in windows vs raw rows (minority classes squeezed further?)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Config (must match config_proto.py) ──────────────────────────────────────
DATA_TRAIN   = "UNSW_NB15_training-set.csv"
DATA_TEST    = "UNSW_NB15_testing-set.csv"
SEQ_LEN      = 30
STRIDE       = 15
CAT_COLS     = ['proto', 'service', 'state']
DROP_COLS    = ['id', 'label', 'attack_cat']
ATTACK_TYPES = {
    'Normal':        0,
    'Fuzzers':       1,
    'Analysis':      2,
    'Backdoor':      3,
    'DoS':           4,
    'Exploits':      5,
    'Generic':       6,
    'Reconnaissance':7,
    'Shellcode':     8,
    'Worms':         9,
}
LABEL_TO_NAME = {v: k for k, v in ATTACK_TYPES.items()}

# ─────────────────────────────────────────────────────────────────────────────

def load_labels(path):
    """Load just the label column + attack_cat for analysis (no scaling needed)."""
    df = pd.read_csv(path)
    df['y'] = df['attack_cat'].map(ATTACK_TYPES).fillna(0).astype(int)
    return df['y'].values


def analyze_purity(y_flat, seq_len, stride, split_name):
    print(f"\n{'='*60}")
    print(f"  Sequence Purity Analysis — {split_name}")
    print(f"  seq_len={seq_len}  stride={stride}")
    print(f"  Raw rows: {len(y_flat):,}")
    print(f"{'='*60}")

    # ── Raw class distribution ────────────────────────────────────────────────
    print("\nRaw class distribution:")
    raw_classes, raw_counts = np.unique(y_flat, return_counts=True)
    for cls, cnt in zip(raw_classes, raw_counts):
        pct = 100.0 * cnt / len(y_flat)
        name = LABEL_TO_NAME.get(cls, str(cls))
        print(f"  {name:<16s}  ({cls})  {cnt:>6d} rows  ({pct:5.2f}%)")

    # ── Build all windows with full label history ─────────────────────────────
    n_seq = (len(y_flat) - seq_len) // stride + 1
    seq_labels       = np.zeros(n_seq, dtype=int)     # label of last timestep
    window_labels    = np.zeros((n_seq, seq_len), dtype=int)  # all timestep labels

    for i in range(n_seq):
        start = i * stride
        window_labels[i] = y_flat[start: start + seq_len]
        seq_labels[i]    = y_flat[start + seq_len - 1]

    print(f"\nSequence count: {n_seq:,}")

    # ── Per-class purity statistics ───────────────────────────────────────────
    classes_in_seqs = np.unique(seq_labels)

    col1 = 'Class'
    col2 = 'Sequences'
    col3 = 'AvgPurity'
    col4 = 'Pure(100%)'
    col5 = 'Dominant(>50%)'
    col6 = 'LastOnly(<5%)'

    header = (
        f"  {col1:<16s}  {col2:>10s}  {col3:>10s}  "
        f"{col4:>12s}  {col5:>14s}  {col6:>14s}"
    )
    print("\n" + header)
    print("  " + "-" * (len(header) - 2))

    purity_per_class = {}
    for cls in classes_in_seqs:
        mask         = seq_labels == cls
        windows_cls  = window_labels[mask]            # shape (n_cls, 30)
        n_cls        = windows_cls.shape[0]

        # Purity = fraction of timesteps matching the class label
        match        = (windows_cls == cls)           # (n_cls, 30) bool
        purity_per_seq = match.mean(axis=1)           # (n_cls,)

        avg_purity    = purity_per_seq.mean()
        n_pure        = (purity_per_seq == 1.0).sum()         # all 30 match
        n_dominant    = (purity_per_seq >  0.5).sum()         # >50% match
        n_last_only   = (purity_per_seq <= 1.0/seq_len).sum() # only last matches

        purity_per_class[cls] = avg_purity
        name = LABEL_TO_NAME.get(cls, str(cls))

        print(
            f"  {name:<16s}  {n_cls:>10d}  {avg_purity:>10.3f}  "
            f"{n_pure:>8d} ({100*n_pure/n_cls:5.1f}%)  "
            f"{n_dominant:>8d} ({100*n_dominant/n_cls:5.1f}%)  "
            f"{n_last_only:>8d} ({100*n_last_only/n_cls:5.1f}%)"
        )

    # ── Sequence class distribution vs raw ───────────────────────────────────
    print("\nClass frequency shift: raw rows → sequences")
    seq_classes, seq_counts = np.unique(seq_labels, return_counts=True)
    seq_count_map = dict(zip(seq_classes, seq_counts))
    raw_count_map = dict(zip(raw_classes, raw_counts))

    print(f"  {'Class':<16s}  {'Raw%':>6s}  {'Seq%':>6s}  {'Ratio':>6s}  Note")
    print("  " + "-" * 60)
    for cls in sorted(ATTACK_TYPES.values()):
        if cls not in raw_count_map:
            continue
        name    = LABEL_TO_NAME[cls]
        raw_pct = 100.0 * raw_count_map.get(cls, 0) / len(y_flat)
        seq_pct = 100.0 * seq_count_map.get(cls, 0) / n_seq
        ratio   = seq_pct / raw_pct if raw_pct > 0 else float('nan')
        note    = "AMPLIFIED" if ratio > 1.5 else ("SUPPRESSED" if ratio < 0.5 else "")
        print(f"  {name:<16s}  {raw_pct:>6.2f}  {seq_pct:>6.2f}  {ratio:>6.2f}  {note}")

    # ── Summary verdict ───────────────────────────────────────────────────────
    print("\n--- VERDICT ---")
    if purity_per_class:
        most_pure   = max(purity_per_class, key=purity_per_class.get)
        least_pure  = min(purity_per_class, key=purity_per_class.get)
        gap = purity_per_class[most_pure] - purity_per_class[least_pure]
        print(f"  Highest purity: {LABEL_TO_NAME[most_pure]:<16s} {purity_per_class[most_pure]:.3f}")
        print(f"  Lowest  purity: {LABEL_TO_NAME[least_pure]:<16s} {purity_per_class[least_pure]:.3f}")
        print(f"  Purity gap    : {gap:.3f}")
        if gap > 0.3:
            print("  >> SIGNIFICANT purity gap between classes.")
            print("     High-purity classes train with clean same-class context.")
            print("     Low-purity classes train with mostly other-class noise.")
            print("     This creates UNEQUAL embedding quality → contributes to")
            print("     the bimodal confidence distribution.")
        else:
            print("  >> Purity is roughly uniform across classes.")
            print("     Sequence impurity is NOT the primary cause of bimodal distribution.")


def main():
    print("Loading training labels ...")
    y_train = load_labels(DATA_TRAIN)
    print("Loading test labels ...")
    y_test  = load_labels(DATA_TEST)

    analyze_purity(y_train, SEQ_LEN, STRIDE, "TRAIN")
    analyze_purity(y_test,  SEQ_LEN, STRIDE, "TEST")

    # ── Additional: what does a typical minority-class window look like? ──────
    print("\n" + "="*60)
    print("  Sample window composition for Shellcode (8) and Worms (9)")
    print("="*60)
    for y_flat, split in [(y_train, "TRAIN"), (y_test, "TEST")]:
        for target_cls in [8, 9]:  # Shellcode, Worms
            name = LABEL_TO_NAME[target_cls]
            found = 0
            print(f"\n  [{split}] First 3 windows labeled as '{name}':")
            for i in range(0, len(y_flat) - SEQ_LEN + 1, STRIDE):
                if y_flat[i + SEQ_LEN - 1] == target_cls:
                    window = y_flat[i: i + SEQ_LEN]
                    classes_in_w = [LABEL_TO_NAME.get(c, str(c)) for c in window]
                    same = sum(1 for c in window if c == target_cls)
                    print(f"    window content: {classes_in_w}")
                    print(f"    → {same}/{SEQ_LEN} timesteps are '{name}' ({100*same/SEQ_LEN:.0f}%)")
                    found += 1
                    if found >= 3:
                        break
            if found == 0:
                print(f"    [no windows found for {name} in {split}]")


if __name__ == "__main__":
    main()
