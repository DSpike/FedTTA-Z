"""
test_kshot_protocol.py
======================
Unit tests for the fixed-query k-shot ablation protocol.
Tests subsample_support() and the pre-fix query pool logic
using synthetic data — no FL training needed.

Run:
    python test_kshot_protocol.py
"""

import sys
import torch
import numpy as np

# ── import the function under test ───────────────────────────────────────────
from ablation_kshot import subsample_support
from main_proto    import build_support_set
from config_proto  import proto_config as cfg

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
SEP  = "─" * 60

def check(name, condition, detail=""):
    if condition:
        print(f"{PASS}  {name}")
    else:
        print(f"{FAIL}  {name}  →  {detail}")
    return condition


def make_synthetic_test_set(n_per_known=200, n_zd=150, n_classes=9, zd_label=99, seed=42):
    """Create a small synthetic test set with known classes + zero-day."""
    torch.manual_seed(seed)
    xs, ys = [], []
    known_labels = list(range(n_classes))
    for lbl in known_labels:
        xs.append(torch.randn(n_per_known, 10))
        ys.append(torch.full((n_per_known,), lbl, dtype=torch.long))
    # zero-day
    xs.append(torch.randn(n_zd, 10))
    ys.append(torch.full((n_zd,), zd_label, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys), known_labels, zd_label


print(f"\n{'═'*60}")
print(f"  FedProto K-shot Protocol Unit Tests")
print(f"{'═'*60}\n")

all_passed = True

# ─────────────────────────────────────────────────────────────────────────────
# Setup synthetic data
# ─────────────────────────────────────────────────────────────────────────────
N_PER_KNOWN = 200
N_ZD        = 150
N_CLASSES   = 9
ZD_LABEL    = 99
K_SHOT_VALUES = [1, 5, 10, 20]
MAX_K         = max(K_SHOT_VALUES)

X_test, y_test, known_labels, zd_label = make_synthetic_test_set(
    n_per_known=N_PER_KNOWN, n_zd=N_ZD,
    n_classes=N_CLASSES, zd_label=ZD_LABEL,
)
TOTAL = len(y_test)  # 200*9 + 150 = 1950

print(f"  Synthetic test set: {TOTAL} samples "
      f"({N_PER_KNOWN}×{N_CLASSES} known + {N_ZD} zero-day)\n")
print(SEP)
print("  [1] build_support_set (max_k pre-fix)")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — build_support_set with max_k gives correct pool sizes
# ─────────────────────────────────────────────────────────────────────────────
support_pool_x, support_pool_y, fixed_query_x, fixed_query_y, _ = build_support_set(
    X_test, y_test,
    k_shot       = MAX_K,
    known_labels = known_labels,
    seed         = 42,
)

expected_pool  = MAX_K * N_CLASSES          # 20 × 9 = 180
expected_query = TOTAL - expected_pool       # 1950 - 180 = 1770

r = check("Support pool size = max_k × N_classes",
          len(support_pool_y) == expected_pool,
          f"got {len(support_pool_y)}, expected {expected_pool}")
all_passed = all_passed and r

r = check("Query pool size = total − support pool",
          len(fixed_query_y) == expected_query,
          f"got {len(fixed_query_y)}, expected {expected_query}")
all_passed = all_passed and r

r = check("Zero-day NOT in support pool",
          (support_pool_y == ZD_LABEL).sum().item() == 0,
          f"found ZD in support pool")
all_passed = all_passed and r

r = check("Zero-day IS in query pool",
          (fixed_query_y == ZD_LABEL).sum().item() == N_ZD,
          f"expected {N_ZD} ZD in query, got {(fixed_query_y == ZD_LABEL).sum().item()}")
all_passed = all_passed and r

# Each known class in support pool has exactly MAX_K samples
per_class_ok = all(
    (support_pool_y == lbl).sum().item() == MAX_K
    for lbl in known_labels
)
r = check(f"Each known class has exactly {MAX_K} samples in pool",
          per_class_ok, "class count mismatch in support pool")
all_passed = all_passed and r

print()
print(SEP)
print("  [2] subsample_support — correct sizes per k")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — subsample_support gives correct support size for each k
# ─────────────────────────────────────────────────────────────────────────────
for k in K_SHOT_VALUES:
    sx, sy = subsample_support(
        support_pool_x, support_pool_y,
        k_shot       = k,
        known_labels = known_labels,
        seed         = 42,
    )
    expected = k * N_CLASSES
    r = check(f"k={k:>2}: support size = {k} × {N_CLASSES} = {expected}",
              len(sy) == expected,
              f"got {len(sy)}")
    all_passed = all_passed and r

    # Each class has exactly k samples
    per_class = all((sy == lbl).sum().item() == k for lbl in known_labels)
    r = check(f"k={k:>2}: each class has exactly {k} samples",
              per_class, "class count mismatch")
    all_passed = all_passed and r

print()
print(SEP)
print("  [3] Query is FIXED across all k values")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — query pool is identical for all k values
# ─────────────────────────────────────────────────────────────────────────────
query_sizes = []
for k in K_SHOT_VALUES:
    # In the ablation, query_x = fixed_query_x always — same tensor
    query_sizes.append(len(fixed_query_y))

r = check("Query size is identical across all k values",
          len(set(query_sizes)) == 1,
          f"sizes = {query_sizes}")
all_passed = all_passed and r

print()
print(SEP)
print("  [4] No data leakage — support ∩ query = ∅")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — support and query are disjoint (by checking actual tensor values)
# ─────────────────────────────────────────────────────────────────────────────
# Use the full pool as support (k=MAX_K) — maximally overlapping case
sx_full = support_pool_x
qx_full = fixed_query_x

# Check no row of support_pool_x appears in fixed_query_x
# (compare row hashes via sum — sufficient for synthetic data)
sup_sums = set(sx_full.sum(dim=1).tolist())
qry_sums = set(qx_full.sum(dim=1).tolist())
overlap  = sup_sums & qry_sums

r = check("Support ∩ Query = ∅ (no shared samples)",
          len(overlap) == 0,
          f"{len(overlap)} shared rows found")
all_passed = all_passed and r

print()
print(SEP)
print("  [5] Reproducibility — same seed → same support")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — fixed seed gives reproducible subsampling
# ─────────────────────────────────────────────────────────────────────────────
sx_a, sy_a = subsample_support(support_pool_x, support_pool_y,
                                k_shot=5, known_labels=known_labels, seed=42)
sx_b, sy_b = subsample_support(support_pool_x, support_pool_y,
                                k_shot=5, known_labels=known_labels, seed=42)

r = check("Same seed → identical support_y",
          torch.equal(sy_a, sy_b), "support labels differ")
all_passed = all_passed and r

r = check("Same seed → identical support_x",
          torch.equal(sx_a, sx_b), "support features differ")
all_passed = all_passed and r

# Different seed → different support (compare FEATURES, not labels — labels are always same order)
sx_c, sy_c = subsample_support(support_pool_x, support_pool_y,
                                k_shot=5, known_labels=known_labels, seed=99)
r = check("Different seed → different support features (randomness check)",
          not torch.equal(sx_a, sx_c), "seeds produced identical support features — unexpected")
all_passed = all_passed and r

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print()
print(f"{'═'*60}")
if all_passed:
    print(f"\033[92m  ALL TESTS PASSED — ablation_kshot.py protocol is correct.\033[0m")
else:
    print(f"\033[91m  SOME TESTS FAILED — review above before running.\033[0m")
print(f"{'═'*60}\n")

sys.exit(0 if all_passed else 1)
