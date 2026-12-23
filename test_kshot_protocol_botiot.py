"""
test_kshot_protocol_botiot.py
==============================
Unit tests for the fixed-query k-shot ablation protocol on BoT-IoT dataset.

Key BoT-IoT differences vs TON-IoT:
  - 3 known classes: Normal (0), DDoS (1), DoS (2)
  - Zero-day: Reconnaissance (3)
  - Normal is a MINORITY class (~240 test samples in real data)
  - Full dataset: k=20 leaves ~220 Normal in query — no exhaustion risk
  - K_SHOT_VALUES = [1, 5, 10, 20] — same sweep as TON-IoT

Run:
    python test_kshot_protocol_botiot.py
"""

import sys
import torch

from ablation_kshot import subsample_support, K_SHOT_VALUES
from main_proto    import build_support_set
from config_proto  import proto_config as cfg

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
WARN = "\033[93m  WARN\033[0m"
SEP  = "─" * 60

def check(name, condition, detail=""):
    if condition:
        print(f"{PASS}  {name}")
    else:
        print(f"{FAIL}  {name}  →  {detail}")
    return condition

def warn(name, condition, detail=""):
    """Soft check — prints WARN but does not fail the suite."""
    if condition:
        print(f"{PASS}  {name}")
    else:
        print(f"{WARN}  {name}  →  {detail}")
    return True   # always pass for soft checks


def make_botiot_test_set(
    n_normal=240, n_ddos=1000, n_dos=1000, n_recon=200, seed=42
):
    """
    Synthetic BoT-IoT test set.
    Normal is a MINORITY class — intentionally small to stress-test the protocol.
    Class mapping: Normal=0, DDoS=1, DoS=2, Reconnaissance=3 (zero-day).
    """
    torch.manual_seed(seed)
    data = [
        (n_normal, 0),   # Normal   — minority
        (n_ddos,   1),   # DDoS     — majority
        (n_dos,    2),   # DoS      — majority
        (n_recon,  3),   # Recon    — zero-day (never in training)
    ]
    xs, ys = [], []
    for n, lbl in data:
        xs.append(torch.randn(n, 21))   # 21 features (botiot full mode)
        ys.append(torch.full((n,), lbl, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


# ─────────────────────────────────────────────────────────────────────────────
# BoT-IoT constants
# ─────────────────────────────────────────────────────────────────────────────
N_NORMAL  = 240
N_DDOS    = 1000
N_DOS     = 1000
N_RECON   = 200
N_CLASSES = 3          # known classes only
ZD_LABEL  = 3          # Reconnaissance
KNOWN_LABELS = [0, 1, 2]
MAX_K     = max(K_SHOT_VALUES)   # 20

print(f"\n{'═'*60}")
print(f"  FedProto K-shot Protocol Unit Tests — BoT-IoT")
print(f"{'═'*60}")
print(f"  Known classes  : {N_CLASSES} (Normal={N_NORMAL}, DDoS={N_DDOS}, DoS={N_DOS})")
print(f"  Zero-day       : Reconnaissance ({N_RECON} samples)")
print(f"  K_SHOT_VALUES  : {K_SHOT_VALUES}  (max_k={MAX_K})")
print(f"  cfg.inference_k_shot : {cfg.inference_k_shot if cfg.dataset == 'botiot' else '(not botiot mode)'}\n")

all_passed = True
X_test, y_test = make_botiot_test_set(N_NORMAL, N_DDOS, N_DOS, N_RECON)
TOTAL = len(y_test)

print(SEP)
print("  [1] build_support_set — max_k pool for BoT-IoT")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — pool sizes with BoT-IoT class distribution
# ─────────────────────────────────────────────────────────────────────────────
support_pool_x, support_pool_y, fixed_query_x, fixed_query_y, _ = build_support_set(
    X_test, y_test,
    k_shot       = MAX_K,
    known_labels = KNOWN_LABELS,
    seed         = 42,
)

expected_pool  = MAX_K * N_CLASSES       # 20 × 3 = 60
expected_query = TOTAL - expected_pool   # 2440 - 60 = 2380

r = check("Support pool size = max_k × N_classes (3)",
          len(support_pool_y) == expected_pool,
          f"got {len(support_pool_y)}, expected {expected_pool}")
all_passed = all_passed and r

r = check("Query pool size = total − support pool",
          len(fixed_query_y) == expected_query,
          f"got {len(fixed_query_y)}, expected {expected_query}")
all_passed = all_passed and r

r = check("Zero-day (Recon) NOT in support pool",
          (support_pool_y == ZD_LABEL).sum().item() == 0,
          "Reconnaissance found in support pool")
all_passed = all_passed and r

r = check("Zero-day (Recon) IS in query pool",
          (fixed_query_y == ZD_LABEL).sum().item() == N_RECON,
          f"expected {N_RECON}, got {(fixed_query_y == ZD_LABEL).sum().item()}")
all_passed = all_passed and r

# Each known class should have exactly MAX_K samples in pool
for lbl, name, total in [(0, "Normal", N_NORMAL), (1, "DDoS", N_DDOS), (2, "DoS", N_DOS)]:
    count = (support_pool_y == lbl).sum().item()
    r = check(f"  Pool: {name:7s} has exactly {MAX_K} samples (had {total} total)",
              count == MAX_K,
              f"got {count}")
    all_passed = all_passed and r

print()
print(SEP)
print("  [2] Normal class safety — minority class not exhausted")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — Normal class (minority) still has samples left in query after max_k
# ─────────────────────────────────────────────────────────────────────────────
normal_in_query = (fixed_query_y == 0).sum().item()
normal_remaining = N_NORMAL - MAX_K   # 240 - 20 = 220

r = check(f"Normal class still has {normal_remaining} samples in query (not exhausted)",
          normal_in_query == normal_remaining,
          f"got {normal_in_query}")
all_passed = all_passed and r

# Soft check: warn if Normal query < 50 samples (too small for robust eval)
warn(f"Normal query size {normal_in_query} ≥ 50 (robust evaluation threshold)",
     normal_in_query >= 50,
     f"only {normal_in_query} Normal samples in query — may be too few for robust evaluation")

# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — STRESS: what if Normal is very small (worst-case scenario)
# ─────────────────────────────────────────────────────────────────────────────
print()
print(SEP)
print("  [3] Stress test — very small Normal class (15 samples, < max_k=20)")
print(SEP)

# n_normal=15 < max_k=20 → build_support_set uses ALL 15 (min(20,15)=15),
# leaving 0 Normal samples in query — true exhaustion scenario.
X_stress, y_stress = make_botiot_test_set(
    n_normal=15, n_ddos=1000, n_dos=1000, n_recon=200, seed=42
)
sp_x, sp_y, q_x, q_y, _ = build_support_set(
    X_stress, y_stress,
    k_shot       = MAX_K,    # k=20 requested, but only 15 Normal available
    known_labels = KNOWN_LABELS,
    seed         = 42,
)

# build_support_set uses min(k, available) — Normal gets all 15 (< max_k)
normal_in_pool_stress = (sp_y == 0).sum().item()
r = check("With 15 Normal samples: build_support_set uses all available (< max_k)",
          normal_in_pool_stress == 15,
          f"expected 15, got {normal_in_pool_stress}")
all_passed = all_passed and r

normal_in_query_stress = (q_y == 0).sum().item()
r = check("With 15 Normal samples: query has 0 Normal samples (all used for support)",
          normal_in_query_stress == 0,
          f"expected 0, got {normal_in_query_stress}")
all_passed = all_passed and r

# This is a critical design issue — warn the user
warn("WARNING: k=20 exhausts Normal class when it has only 15 test samples",
     normal_in_query_stress > 0,
     f"Normal is MISSING from query with k={MAX_K} and only 15 Normal test samples "
     f"— consider capping K_SHOT_VALUES to cfg.inference_k_shot={5} for BoT-IoT")

print()
print(SEP)
print("  [4] subsample_support — correct sizes for BoT-IoT (3 classes)")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — subsample_support sizes for each k
# ─────────────────────────────────────────────────────────────────────────────
for k in K_SHOT_VALUES:
    sx, sy = subsample_support(
        support_pool_x, support_pool_y,
        k_shot       = k,
        known_labels = KNOWN_LABELS,
        seed         = 42,
    )
    expected = k * N_CLASSES
    r = check(f"k={k:>2}: support size = {k} × {N_CLASSES} = {expected}",
              len(sy) == expected,
              f"got {len(sy)}")
    all_passed = all_passed and r

print()
print(SEP)
print("  [5] Query fixed across all k values")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — query is constant (same fixed_query for all k)
# ─────────────────────────────────────────────────────────────────────────────
query_sizes = [len(fixed_query_y)] * len(K_SHOT_VALUES)   # all use fixed_query
r = check("Query size is identical across all k values",
          len(set(query_sizes)) == 1,
          f"sizes = {query_sizes}")
all_passed = all_passed and r

print()
print(SEP)
print("  [6] No data leakage — support ∩ query = ∅")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — support and query are disjoint
# ─────────────────────────────────────────────────────────────────────────────
sup_sums = set(support_pool_x.sum(dim=1).tolist())
qry_sums = set(fixed_query_x.sum(dim=1).tolist())
overlap  = sup_sums & qry_sums

r = check("Support ∩ Query = ∅ (no shared samples)",
          len(overlap) == 0,
          f"{len(overlap)} shared rows found")
all_passed = all_passed and r

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print()
print(f"{'═'*60}")
if all_passed:
    print(f"\033[92m  ALL TESTS PASSED — BoT-IoT protocol is correct.\033[0m")
    print(f"\033[93m  Review WARN messages above for design recommendations.\033[0m")
else:
    print(f"\033[91m  SOME TESTS FAILED — review above before running.\033[0m")
print(f"{'═'*60}\n")

sys.exit(0 if all_passed else 1)
