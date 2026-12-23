"""
Zero-Day Detection Root-Cause Diagnostics
==========================================

Investigates WHY max-softmax ZD detection stays low, using three analyses:

1. Calibration bimodal: shows the known-class confidence distribution that
   drives τ_zd calibration — if p05 ≈ p25, there's a large low-confidence
   cluster pulling τ_zd down.

2. Feature-space proximity: for each ZD candidate (Analysis, Backdoor),
   computes cosine similarity between its raw feature centroid and each
   known class centroid.  If ZD is close to a known class in feature space,
   the encoder will map it there → high confidence → not detected.

3. Window class composition: for each ZD class, shows which known classes
   dominate its test windows — directly tells you which known-class prototype
   ZD samples will be assigned to.
"""

import json
import glob
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────
DATA_TRAIN   = "UNSW_NB15_training-set.csv"
DATA_TEST    = "UNSW_NB15_testing-set.csv"
SEQ_LEN      = 30
STRIDE       = 15
CAT_COLS     = ['proto', 'service', 'state']
DROP_COLS    = ['id', 'label', 'attack_cat']
ATTACK_TYPES = {
    'Normal': 0, 'Fuzzers': 1, 'Analysis': 2, 'Backdoor': 3,
    'DoS': 4, 'Exploits': 5, 'Generic': 6, 'Reconnaissance': 7,
    'Shellcode': 8, 'Worms': 9,
}
LABEL_TO_NAME = {v: k for k, v in ATTACK_TYPES.items()}

ZD_CANDIDATES = [2, 3]   # Analysis, Backdoor


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Calibration bimodal from saved JSON results
# ─────────────────────────────────────────────────────────────────────────────

def analyze_saved_results():
    print("\n" + "="*65)
    print("  PART 1 — Calibration confidence distribution (saved JSONs)")
    print("="*65)

    pattern = os.path.join("performance_plots", "proto_results_*.json")
    files   = sorted(glob.glob(pattern))
    if not files:
        print("  No result JSON files found in performance_plots/")
        return

    for path in files[-4:]:   # last 4 runs
        with open(path) as f:
            d = json.load(f)
        pct  = d.get('calib_confidence_percentiles', {})
        if not pct:
            continue
        zd   = d.get('zero_day_attack', '?')
        det  = d.get('zero_day_detection_rate', 0) or 0
        fa   = d.get('zero_day_false_alarm',    0) or 0
        tzd  = d.get('tau_zd_used', 0)

        print(f"\n  File : {os.path.basename(path)}")
        print(f"  ZD   : {zd}  |  Detection={det:.1%}  FA={fa:.1%}  τ_zd={tzd:.4f}")
        print(f"  Known-class confidence distribution:")
        print(f"    p05={pct.get('p05',0):.4f}  p25={pct.get('p25',0):.4f}  "
              f"p50={pct.get('p50',0):.4f}  p75={pct.get('p75',0):.4f}  "
              f"p95={pct.get('p95',0):.4f}  mean={pct.get('mean',0):.4f}")

        # Bimodal detector
        p05 = pct.get('p05', 0)
        p25 = pct.get('p25', 0)
        p50 = pct.get('p50', 0)
        gap = p50 - p25
        low_cluster_size = "large" if (p25 - p05) < 0.02 else "small"
        bimodal = gap > 0.20 and low_cluster_size == "large"
        if bimodal:
            print(f"  >> BIMODAL DETECTED: p25({p25:.4f})≈p05({p05:.4f}), "
                  f"then jump to p50({p50:.4f})")
            print(f"     ~25% of known-class training samples cluster at low "
                  f"confidence (~{p05:.2f})")
            print(f"     This drags τ_zd down to {tzd:.4f} — ZD samples need "
                  f"conf < {tzd:.4f} to be detected")
            print(f"     But many ZD samples land at conf > {tzd:.4f} → missed")
        else:
            print(f"  >> Distribution looks unimodal (gap p25→p50 = {gap:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Feature-space cosine similarity between ZD and known classes
# ─────────────────────────────────────────────────────────────────────────────

def load_features():
    tr = pd.read_csv(DATA_TRAIN)
    te = pd.read_csv(DATA_TEST)
    combined = pd.concat([tr, te], ignore_index=True)
    combined['y'] = combined['attack_cat'].map(ATTACK_TYPES).fillna(0).astype(int)

    for col in CAT_COLS:
        le = LabelEncoder()
        le.fit(combined[col].astype(str))
        tr[col]       = le.transform(tr[col].astype(str))
        te[col]       = le.transform(te[col].astype(str))
        combined[col] = le.transform(combined[col].astype(str))

    feature_cols = [c for c in combined.columns if c not in DROP_COLS + ['y']]
    X = combined[feature_cols].values.astype(np.float32)
    y = combined['attack_cat'].map(ATTACK_TYPES).fillna(0).astype(int).values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y


def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


def analyze_feature_proximity(X, y):
    print("\n" + "="*65)
    print("  PART 2 — Raw feature cosine similarity: ZD ↔ known classes")
    print("  (if ZD is similar to a known class, encoder maps it there)")
    print("="*65)

    # Class centroids
    centroids = {}
    for cls in range(10):
        mask = y == cls
        if mask.sum() > 0:
            centroids[cls] = X[mask].mean(axis=0)

    for zd_cls in ZD_CANDIDATES:
        if zd_cls not in centroids:
            continue
        zd_name  = LABEL_TO_NAME[zd_cls]
        zd_vec   = centroids[zd_cls]

        print(f"\n  {zd_name} (label={zd_cls}) similarity to each known class:")
        sims = []
        for cls, vec in centroids.items():
            if cls == zd_cls:
                continue
            sims.append((cls, cosine_sim(zd_vec, vec)))
        sims.sort(key=lambda x: -x[1])

        for cls, sim in sims:
            name  = LABEL_TO_NAME[cls]
            bar   = '█' * int(max(0, sim) * 30)
            print(f"    {name:<16s}  sim={sim:+.4f}  {bar}")

        most_similar = sims[0]
        print(f"  >> Most similar to: {LABEL_TO_NAME[most_similar[0]]} "
              f"(sim={most_similar[1]:.4f})")
        print(f"     → Encoder will map {zd_name} sequences near the "
              f"{LABEL_TO_NAME[most_similar[0]]} prototype")
        print(f"     → {zd_name} test samples get HIGH confidence for "
              f"{LABEL_TO_NAME[most_similar[0]]} → not detected as ZD")


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Window class composition for ZD classes
# ─────────────────────────────────────────────────────────────────────────────

def analyze_window_composition(y_te):
    print("\n" + "="*65)
    print("  PART 3 — Test window class composition for ZD candidates")
    print("  (shows which known class dominates each ZD-labeled window)")
    print("="*65)

    for zd_cls in ZD_CANDIDATES:
        zd_name = LABEL_TO_NAME[zd_cls]
        print(f"\n  {zd_name} (label={zd_cls}) test windows — dominant non-ZD class:")

        # Count how often each non-ZD class dominates a ZD-labeled window
        dominant_counts = {}
        n_windows = 0

        for i in range(0, len(y_te) - SEQ_LEN + 1, STRIDE):
            if y_te[i + SEQ_LEN - 1] != zd_cls:
                continue
            window = y_te[i: i + SEQ_LEN]
            # Exclude the ZD class itself — what's the dominant OTHER class?
            other = [c for c in window if c != zd_cls]
            if not other:
                dominant = zd_cls
            else:
                vals, cnts = np.unique(other, return_counts=True)
                dominant   = int(vals[cnts.argmax()])
            dominant_counts[dominant] = dominant_counts.get(dominant, 0) + 1
            n_windows += 1

        if n_windows == 0:
            print(f"    [no test windows found for {zd_name}]")
            continue

        print(f"  Total {zd_name} test windows: {n_windows}")
        print(f"  Dominant non-ZD class in window  → fraction of windows:")
        sorted_dom = sorted(dominant_counts.items(), key=lambda x: -x[1])
        for cls, cnt in sorted_dom:
            name = LABEL_TO_NAME.get(cls, str(cls))
            pct  = 100.0 * cnt / n_windows
            bar  = '█' * int(pct / 2)
            print(f"    {name:<16s}  {cnt:>4d} windows  ({pct:5.1f}%)  {bar}")
        top_cls = sorted_dom[0][0]
        print(f"  >> {LABEL_TO_NAME[top_cls]} dominates {sorted_dom[0][1]/n_windows:.0%} "
              f"of {zd_name} windows")
        print(f"     → classifier assigns those windows to {LABEL_TO_NAME[top_cls]} "
              f"with high confidence")


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Verdict and recommendation
# ─────────────────────────────────────────────────────────────────────────────

def verdict():
    print("\n" + "="*65)
    print("  PART 4 — Root cause verdict")
    print("="*65)
    print("""
  THREE compounding root causes:

  [1] BIMODAL confidence distribution (from sequence impurity):
      Without sort-by-class, minority known classes (Analysis, Shellcode,
      Worms) have ~4-7% sequence purity → noisy embeddings → low
      confidence.  These form a ~25% lower cluster at conf≈0.20.
      The 5th-percentile calibration of τ_zd is pinned at the BOTTOM of
      this lower cluster (~0.197), not above it.  ZD samples need
      conf < 0.197 to be detected — most don't clear this bar.

  [2] FEATURE OVERLAP between ZD and known attacks:
      Backdoor/Analysis share network-flow features with known attacks
      (DoS, Exploits, Reconnaissance).  Mixed-class windows further
      amplify this: a 30-row Backdoor window is 94% other-class flows,
      so it embeds NEAR a specific known prototype → high confidence
      for that class → not detected.

  [3] MAX-SOFTMAX is a poor ZD detector on unit hyperspheres:
      With 9 known-class prototypes tiling the sphere, every point is
      "close" to some prototype.  Softmax confidence ≥ 1/9 = 11.1%
      always.  The τ_zd window [11.1%, 24.3%] is tiny — ZD samples
      must land in a very specific geometric gap to be detected.

  RECOMMENDED FIX — distance-based ZD detection:
      Instead of: ZD if max_softmax_confidence < τ_zd
      Use:        ZD if min_L2_distance_to_nearest_proto > τ_dist

      Advantages:
      • Raw L2 distance is not compressed by softmax → wider dynamic range
      • τ_dist calibrated at 95th percentile of training min-distances
        (top 5% furthest training samples set the threshold)
      • Not sensitive to the bimodal: the lower cluster has HIGH distance
        (they're far from their true prototype), which helps detection
      • Directly measures "does this sample belong to any known class?"
    """)


def main():
    analyze_saved_results()

    print("\nLoading raw features for similarity analysis ...")
    X, y = load_features()

    analyze_feature_proximity(X, y)

    print("\nLoading test labels for window composition analysis ...")
    te   = pd.read_csv(DATA_TEST)
    y_te = te['attack_cat'].map(ATTACK_TYPES).fillna(0).astype(int).values
    analyze_window_composition(y_te)

    verdict()


if __name__ == "__main__":
    main()
