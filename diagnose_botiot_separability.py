"""
diagnose_botiot_separability.py
================================
Fast diagnostic: t-SNE on RAW features — no FL training needed.

Loads BoT-IoT data, normalises features, runs t-SNE and PCA directly
on the raw feature vectors (including Reconnaissance ZD class).

Answers: is Reconnaissance separable from Normal/DDoS/DoS
         in the INPUT feature space before any learning?

If YES → encoder/threshold issue (fixable without feature changes)
If NO  → feature-level problem (switch to 21-feature full mode)

Usage:
    python diagnose_botiot_separability.py
Runtime: ~1-2 minutes (data load + t-SNE only)
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))

from config_proto import ProtoConfig
from data_loaders.botiot_loader import load_botiot_data

# ── config ────────────────────────────────────────────────────────────────────
cfg = ProtoConfig(dataset='botiot')

label2name = {v: k for k, v in cfg.attack_types.items() if v is not None}
zd_label   = cfg.zero_day_label

COLOURS = {
    0: '#2196F3',   # Normal       – blue
    1: '#FF5722',   # DDoS         – deep orange
    2: '#4CAF50',   # DoS          – green
    3: '#E91E63',   # Recon (ZD)   – pink
}

print("=" * 60)
print("BoT-IoT Raw Feature Separability Diagnostic")
print(f"  ZD class : {cfg.zero_day_attack}  (label={zd_label})")
print(f"  Mode     : 10-best features, seq_len={cfg.sequence_length}")
print("=" * 60)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n[1/3] Loading BoT-IoT ...")
X_train, y_train, X_test, y_test, input_dim = load_botiot_data(
    mode                     = '10best',
    data_path                = cfg.botiot_path,
    attack_types             = cfg.attack_types,
    sequence_length          = cfg.sequence_length,
    stride                   = cfg.sequence_stride,
    seed                     = cfg.seed,
    max_samples_per_majority = cfg.botiot_max_samples_per_majority,
    zero_day_labels          = cfg.zero_day_labels_set,
)

# flatten seq_len=1 tensors → (N, features)
X_np = X_test.numpy().reshape(len(X_test), -1)
y_np = y_test.numpy()

print(f"  Test set : {X_np.shape}  (features={X_np.shape[1]})")
for lbl, name in sorted(label2name.items()):
    n   = (y_np == lbl).sum()
    tag = " ← ZD" if lbl == zd_label else ""
    print(f"    {name:20s}  n={n:5d}{tag}")

# ── 2. Normalise + subsample ──────────────────────────────────────────────────
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X_np)

MAX_ZD    = 1500   # cap ZD samples for t-SNE speed
MAX_OTHER = 500    # cap per known class
rng = np.random.default_rng(cfg.seed)

zd_idx    = np.where(y_np == zd_label)[0]
zd_sub    = rng.choice(zd_idx, min(MAX_ZD, len(zd_idx)), replace=False)

other_parts = []
for lbl in sorted(label2name.keys()):
    if lbl == zd_label:
        continue
    lbl_idx = np.where(y_np == lbl)[0]
    sub     = rng.choice(lbl_idx, min(MAX_OTHER, len(lbl_idx)), replace=False)
    other_parts.append(sub)

idx = np.concatenate([zd_sub] + other_parts)

X_sub = X_sc[idx]
y_sub = y_np[idx]
print(f"\n  Using {len(X_sub)} samples for t-SNE "
      f"({len(zd_sub)} ZD, {len(idx)-len(zd_sub)} known-class)")

# ── 3. PCA (fast, 2-D) ────────────────────────────────────────────────────────
print("\n[2/3] Running PCA ...")
pca_out = PCA(n_components=2, random_state=cfg.seed).fit_transform(X_sub)

# ── 4. t-SNE ─────────────────────────────────────────────────────────────────
print("[3/3] Running t-SNE (perplexity=30) ...")
tsne_out = TSNE(
    n_components=2, perplexity=30,
    random_state=cfg.seed, n_iter=1000, verbose=1
).fit_transform(X_sub)

# ── helper: one scatter plot ──────────────────────────────────────────────────
def make_scatter(ax, coords, labels, title):
    for lbl in np.unique(labels):
        mask   = labels == lbl
        name   = label2name.get(lbl, f"cls{lbl}")
        colour = COLOURS.get(lbl, '#9E9E9E')
        marker = '*' if lbl == zd_label else 'o'
        size   = 80 if lbl == zd_label else 10
        alpha  = 0.95 if lbl == zd_label else 0.45
        label  = f"{name} (ZD, n={mask.sum()})" if lbl == zd_label \
                 else f"{name} (n={mask.sum()})"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=colour, s=size, marker=marker,
                   alpha=alpha, label=label, linewidths=0)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, markerscale=1.4)
    ax.grid(True, alpha=0.3)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
make_scatter(axes[0], pca_out,  y_sub, "PCA — Raw Features (BoT-IoT)")
make_scatter(axes[1], tsne_out, y_sub, "t-SNE — Raw Features (BoT-IoT)")
fig.suptitle(
    "BoT-IoT Feature Separability\n"
    "★ = Reconnaissance (ZD, held-out from training)",
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
out = "diagnose_botiot_raw_separability.png"
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\n  Saved → {out}")

# ── per-feature box-plot (top-4 most discriminative for ZD) ──────────────────
# rank features by |mean_ZD - mean_Normal| / pooled_std
zd_mask  = y_np == zd_label
nr_mask  = y_np == 0          # Normal label=0
feat_sep = []
for f in range(X_np.shape[1]):
    mu_zd = X_np[zd_mask,  f].mean()
    mu_nr = X_np[nr_mask,  f].mean()
    sd    = X_np[:, f].std() + 1e-9
    feat_sep.append(abs(mu_zd - mu_nr) / sd)

feat_sep   = np.array(feat_sep)
top4_idx   = feat_sep.argsort()[::-1][:4]

# feature names from botiot_loader
FEAT_NAMES = ['seq','stddev','N_IN_Conn_P_SrcIP','min','state_number',
              'mean','N_IN_Conn_P_DstIP','drate','srate','max']

fig2, axes2 = plt.subplots(1, 4, figsize=(16, 5))
for ax, fi in zip(axes2, top4_idx):
    fname = FEAT_NAMES[fi] if fi < len(FEAT_NAMES) else f"feat{fi}"
    data_by_class = [
        X_np[y_np == lbl, fi]
        for lbl in sorted(label2name.keys())
    ]
    class_names = [
        f"{label2name[l]}\n(ZD)" if l == zd_label else label2name[l]
        for l in sorted(label2name.keys())
    ]
    bp = ax.boxplot(data_by_class, labels=class_names,
                    patch_artist=True, notch=False)
    for patch, lbl in zip(bp['boxes'], sorted(label2name.keys())):
        patch.set_facecolor(COLOURS.get(lbl, '#9E9E9E'))
        patch.set_alpha(0.7)
    ax.set_title(f"{fname}\n(sep={feat_sep[fi]:.2f})", fontsize=10)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(True, alpha=0.3)

fig2.suptitle(
    "Top-4 Most Discriminative Features for ZD (Reconnaissance) vs Normal",
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
out2 = "diagnose_botiot_features.png"
fig2.savefig(out2, dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f"  Saved → {out2}")

# ── text summary ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE SEPARABILITY SUMMARY")
print("=" * 60)
print(f"  {'Feature':<25s}  ZD-vs-Normal separation score")
for fi in feat_sep.argsort()[::-1]:
    fname = FEAT_NAMES[fi] if fi < len(FEAT_NAMES) else f"feat{fi}"
    bar   = '█' * int(feat_sep[fi] * 10)
    print(f"  {fname:<25s}  {feat_sep[fi]:.3f}  {bar}")

print()
best = feat_sep.max()
if best < 0.5:
    print("  DIAGNOSIS: POOR raw-feature separability for ZD class.")
    print("  → Switching to 21-feature full mode is strongly recommended.")
    print("  → Current 10 features cannot reliably distinguish Reconnaissance.")
elif best < 1.5:
    print("  DIAGNOSIS: MODERATE separability — some features help.")
    print("  → Full 21-feature mode may improve ZDR.")
    print("  → Also check t-SNE plot for cluster structure.")
else:
    print("  DIAGNOSIS: GOOD raw separability exists.")
    print("  → Problem is likely in encoder training or τ_zd calibration.")
    print("  → Features are sufficient; investigate threshold sensitivity.")

print(f"\n  Plots saved:")
print(f"    t-SNE + PCA  → {out}")
print(f"    Feature box  → {out2}")
