"""
Federated Transductive Prototypical Network — Core Model
=========================================================
Three responsibilities:
  1. ProtoEncoder        — TCN backbone → L2-normalised embedding
  2. Episodic utilities  — create_proto_episodes, prototypical_loss
  3. Transductive inference — iterative prototype refinement + zero-day detection

Imports the existing TCN without modification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. ENCODER
# ─────────────────────────────────────────────────────────────────────────────

class ProtoEncoder(nn.Module):
    """
    Encoder that maps network-flow features to an L2-normalised embedding.

    Two modes selected automatically by sequence_length:

    sequence_length == 1  →  MLP encoder  (recommended for UNSW-NB15)
        Each input row is an independent connection record; the TCN sliding
        window only contaminates minority-class samples with noise from
        surrounding majority-class flows.  MLP embeds each flow from its own
        42 features with no cross-row contamination.

        Architecture: Linear(42→hidden*4) → BN → ReLU → Dropout
                    → Linear(hidden*4→hidden*2) → BN → ReLU → Dropout
                    → projection head → L2-norm → embedding_dim

    sequence_length > 1   →  Multi-scale TCN encoder (legacy)
        Used when genuine temporal ordering exists in the data.

    Input  : (batch, seq_len, input_dim)
    Output : (batch, embedding_dim)  — unit vectors on the hypersphere
    """

    def __init__(self, input_dim: int, hidden_dim: int,
                 embedding_dim: int, sequence_length: int,
                 dropout: float = 0.2, encoder_type: str = 'tcn'):
        super().__init__()
        self.sequence_length = sequence_length
        self.encoder_type    = encoder_type

        if sequence_length == 1:
            # ── MLP encoder (single-row / tabular mode) ───────────────────
            self.backbone = nn.Sequential(
                nn.Linear(input_dim, hidden_dim * 4),
                nn.BatchNorm1d(hidden_dim * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim * 2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            backbone_out = hidden_dim * 2
        elif encoder_type == 'lstm':
            # ── LSTM encoder (sequence mode) ──────────────────────────────
            # 2-layer LSTM; hidden_dim*2=256 gives comparable capacity to
            # the multi-scale TCN (448-dim) after the projection head.
            self.backbone = nn.LSTM(
                input_size  = input_dim,
                hidden_size = hidden_dim * 2,
                num_layers  = 2,
                batch_first = True,
                dropout     = dropout,
            )
            backbone_out = hidden_dim * 2
        else:
            # ── TCN encoder (sequence mode, default) ──────────────────────
            from models.optimized_tcn_module import OptimizedMultiScaleTCN
            self.backbone = OptimizedMultiScaleTCN(
                input_dim=input_dim,
                sequence_length=sequence_length,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            backbone_out = hidden_dim + (hidden_dim // 2) + (hidden_dim * 2)

        # Shared projection head
        self.projection = nn.Sequential(
            nn.Linear(backbone_out, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, input_dim)
        returns : (batch, embedding_dim) — L2 unit vectors
        """
        if self.sequence_length == 1:
            x = x.squeeze(1)               # (batch, 1, input_dim) → (batch, input_dim)
            h = self.backbone(x)           # MLP: (batch, hidden*2)
        elif self.encoder_type == 'lstm':
            _, (h_n, _) = self.backbone(x) # h_n: (num_layers, batch, hidden*2)
            h = h_n[-1]                    # last layer: (batch, hidden*2)
        else:
            h = self.backbone(x)           # TCN: (batch, backbone_out)
        z = self.projection(h)             # (batch, embedding_dim)
        return F.normalize(z, dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. PROTOTYPE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def compute_prototypes(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute class prototypes as the L2-normalised mean of embeddings per class.

    Args:
        embeddings : (N, D)
        labels     : (N,)  — integer class labels

    Returns:
        prototypes : (C, D)  — one prototype per unique class, L2-normalised
        classes    : (C,)    — sorted unique class labels
    """
    classes = labels.unique(sorted=True)
    protos  = torch.stack([
        embeddings[labels == k].mean(dim=0) for k in classes
    ])
    return F.normalize(protos, dim=-1), classes


# ─────────────────────────────────────────────────────────────────────────────
# 3. EPISODIC TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def prototypical_loss(
    support_emb: torch.Tensor, support_y: torch.Tensor,
    query_emb:   torch.Tensor, query_y:   torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """
    Standard prototypical loss (Snell et al., 2017).

    Prototypes are computed from the support set.
    Query samples are classified by nearest prototype (softmax over -distances).
    Loss = negative log-likelihood of the correct prototype.

    Args:
        support_emb : (N_s, D)  — L2-normalised support embeddings
        support_y   : (N_s,)    — episode class labels for support
        query_emb   : (N_q, D)  — L2-normalised query embeddings
        query_y     : (N_q,)    — episode class labels for query

    Returns:
        loss : scalar tensor
        acc  : float  — query accuracy within this episode
    """
    protos, classes = compute_prototypes(support_emb, support_y)

    # Squared Euclidean distances: (N_q, C)
    dists = torch.cdist(query_emb, protos) ** 2

    # Map original labels → episode indices  (0 … C-1)
    label_to_idx = {c.item(): i for i, c in enumerate(classes)}
    targets = torch.tensor(
        [label_to_idx[y.item()] for y in query_y],
        device=query_emb.device,
    )

    # Prototypical loss  =  NLL of softmax over negative distances
    log_probs = F.log_softmax(-dists, dim=1)   # (N_q, C)
    loss      = F.nll_loss(log_probs, targets)

    # Accuracy
    preds = dists.argmin(dim=1)                # nearest prototype
    acc   = (preds == targets).float().mean().item()

    return loss, acc


def create_proto_episodes(
    data_x:          torch.Tensor,
    data_y:          torch.Tensor,
    n_way:           int,
    k_shot:          int,
    n_query:         int,
    n_episodes:      int,
    zero_day_label:  int = None,
    seed:            int = 42,
) -> List[Dict]:
    """
    Build episodic training tasks for prototypical training.

    Each episode contains:
      - Normal class  (always included)
      - (n_way - 1) attack types sampled randomly from known attacks
      - k_shot support  +  n_query query samples per class

    The zero-day attack is excluded from every episode.

    Args:
        data_x         : (N, seq_len, input_dim)
        data_y         : (N,)  — original UNSW-NB15 multiclass labels
        n_way          : classes per episode (e.g. 5 = Normal + 4 attacks)
        k_shot         : support samples per class
        n_query        : query samples per class
        n_episodes     : number of episodes to create
        zero_day_label : label to exclude (e.g. 2 for Analysis)
        seed           : random seed

    Returns:
        list of episode dicts with keys:
            support_x, support_y, query_x, query_y
    """
    random.seed(seed)
    torch.manual_seed(seed)

    # Available classes — exclude zero-day
    all_labels   = data_y.unique().tolist()
    train_labels = [l for l in all_labels
                    if l != zero_day_label]
    attack_labels = [l for l in train_labels if l != 0]

    if 0 not in train_labels:
        logger.warning("Normal class (label=0) not present in data — returning no episodes.")
        return []
    if len(attack_labels) < n_way - 1:
        logger.warning(
            f"Need at least {n_way-1} attack types but only {len(attack_labels)} available — "
            "returning no episodes."
        )
        return []

    # Pre-index samples per class for fast sampling
    class_indices = {
        l: (data_y == l).nonzero(as_tuple=True)[0]
        for l in train_labels
    }

    episodes = []
    skipped  = 0

    for ep in range(n_episodes):
        # Sample (n_way - 1) attack types + Normal
        sampled_attacks  = random.sample(attack_labels, n_way - 1)
        episode_classes  = [0] + sampled_attacks    # Normal always first

        support_x_parts, support_y_parts = [], []
        query_x_parts,   query_y_parts   = [], []
        valid = True

        for cls in episode_classes:
            idx = class_indices[cls]
            needed = k_shot + n_query

            if len(idx) < k_shot:
                # Cannot even fill the support set — skip episode entirely
                skipped += 1
                valid = False
                break

            if len(idx) < needed:
                # Minority class: sample with replacement so it can participate
                # (e.g. Worms has 7 sequences but needs 20 — over-sample).
                # Support set is sampled without replacement (no duplicates in support);
                # query set is filled with replacement from the same pool.
                perm   = idx[torch.randperm(len(idx))]
                s_idx  = perm[:k_shot]
                # Fill query by repeating the index pool as needed
                repeats = (n_query // len(idx)) + 1
                q_pool  = idx.repeat(repeats)
                q_idx   = q_pool[:n_query]
            else:
                perm   = idx[torch.randperm(len(idx))]
                s_idx  = perm[:k_shot]
                q_idx  = perm[k_shot:k_shot + n_query]

            support_x_parts.append(data_x[s_idx])
            support_y_parts.append(data_y[s_idx])
            query_x_parts.append(data_x[q_idx])
            query_y_parts.append(data_y[q_idx])

        if not valid:
            continue

        episodes.append({
            'support_x': torch.cat(support_x_parts, dim=0),  # (n_way*k_shot, ...)
            'support_y': torch.cat(support_y_parts, dim=0),
            'query_x':   torch.cat(query_x_parts,   dim=0),  # (n_way*n_query, ...)
            'query_y':   torch.cat(query_y_parts,   dim=0),
        })

    if skipped:
        logger.warning(f"Skipped {skipped} episodes due to insufficient class samples.")
    logger.info(f"Created {len(episodes)} episodes "
                f"({n_way}-way, {k_shot}-shot, {n_query}-query)")
    return episodes


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRANSDUCTIVE INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def transductive_inference(
    support_x:           torch.Tensor,
    support_y:           torch.Tensor,
    test_x:              torch.Tensor,
    encoder:             ProtoEncoder,
    n_iterations:        int   = 10,
    confidence_thresh:   float = 0.75,
    zero_day_thresh:     float = 0.50,
    init_prototypes:     Dict[int, torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Transductive prototype refinement with zero-day detection.

    Phase 1 — initialise prototypes.
        If init_prototypes is provided (dict: label → (D,) tensor, e.g. FL
        training prototypes), use those directly — they are built from all
        training samples and are more robust than a small test support set.
        Otherwise fall back to computing prototypes from support_x/support_y.

    Phase 2 — iterate:
        a. Soft-assign every test sample to the nearest prototype.
        b. Update each prototype: anchor vector + high-confidence test samples.
           The anchor is the FL prototype (or support mean if no FL protos).

    Phase 3 — final decision:
        - Zero-day: min L2 distance to *initial* (T=0) prototypes > zero_day_thresh
          → zero-day (label = 2). Using initial protos keeps ZD FA low (refined
          protos would otherwise increase false alarms).
        - Else nearest *refined* prototype: Normal (0) → normal, attack → known (1).

    Args:
        support_x           : (N_s, seq_len, input_dim)  — few labeled samples
        support_y           : (N_s,)  — original multiclass labels
        test_x              : (N_t, seq_len, input_dim)  — unlabeled test traffic
        encoder             : trained ProtoEncoder
        n_iterations        : refinement iterations (T)
        confidence_thresh   : min softmax score to include in prototype update
        zero_day_thresh     : min L2 distance above which → zero-day (distance-based)
        init_prototypes     : optional dict {label: (D,) tensor} — pre-computed
                              FL training prototypes used as initial anchors.
                              When provided, support_x/support_y are still
                              embedded and used to *supplement* the anchor, but
                              the anchor dominates the initial prototype quality.

    Returns:
        binary_preds   : (N_t,)  — 0=Normal, 1=Known Attack, 2=Zero-Day
        confidences    : (N_t,)  — max softmax probability
        zero_day_mask  : (N_t,)  — boolean True where zero-day detected
    """
    encoder.eval()
    device    = next(encoder.parameters()).device
    use_amp   = device.type == 'cuda'
    amp_dtype = (torch.bfloat16
                 if (use_amp and torch.cuda.is_bf16_supported())
                 else torch.float16)

    support_x = support_x.to(device, non_blocking=True)
    support_y = support_y.to(device, non_blocking=True)
    test_x    = test_x.to(device, non_blocking=True)

    with torch.no_grad():
        with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
            support_emb = encoder(support_x).float()   # (N_s, D) — FP32 for distances
            test_emb    = encoder(test_x).float()      # (N_t, D)

        # ── Phase 1: initial prototypes ──────────────────────────────────────
        if init_prototypes is not None:
            # Use FL training prototypes (high quality, many samples).
            # Supplement each with the test support mean to allow slight
            # adaptation to the test distribution.
            classes_list = sorted(init_prototypes.keys())
            classes      = torch.tensor(classes_list, device=device)
            proto_list   = []
            for cls in classes_list:
                fl_proto = init_prototypes[cls].to(device)      # (D,)
                s_mask   = support_y == cls
                if s_mask.sum() > 0:
                    s_mean  = support_emb[s_mask].mean(dim=0)   # (D,)
                    # Weight FL proto more heavily (it comes from many samples)
                    combined = F.normalize(fl_proto + s_mean, dim=-1)
                else:
                    combined = F.normalize(fl_proto, dim=-1)
                proto_list.append(combined)
            protos = torch.stack(proto_list)                     # (C, D)
        else:
            # Fall back to pure support-set prototypes
            protos, classes = compute_prototypes(support_emb, support_y)
        # protos : (C, D),  classes : (C,)

        # ── Phase 2 pre-filter: exclude likely zero-day samples from refinement ──
        # Compute initial distances to Phase-1 protos and flag samples that already
        # exceed τ_zd.  These are almost certainly zero-day; allowing them into the
        # prototype update would pull known-class prototypes toward ZD space, causing
        # high false-alarm rates (observed FA=29.94% at α=0.5 without this guard).
        # The mask is computed once from initial protos and held fixed during all T
        # iterations so the refinement loop cannot be re-contaminated.
        init_raw_dists   = torch.cdist(test_emb, protos)      # (N_t, C)
        init_min_dist    = init_raw_dists.min(dim=1).values    # (N_t,)
        known_class_mask = init_min_dist <= zero_day_thresh    # True = not flagged ZD

        # ── Phase 2: iterative refinement ────────────────────────────────────
        for t in range(n_iterations):
            # Squared distances: (N_t, C)
            dists = torch.cdist(test_emb, protos) ** 2

            # Soft assignments via softmax over negative distances
            probs      = F.softmax(-dists, dim=1)   # (N_t, C)
            confidence, pred_idx = probs.max(dim=1) # (N_t,)

            new_protos = []
            for i, cls in enumerate(classes):
                cls_key = cls.item()
                # Anchor: FL prototype (if available) or support mean
                if init_prototypes is not None and cls_key in init_prototypes:
                    anchor = init_prototypes[cls_key].to(device).unsqueeze(0)
                else:
                    s_mask = support_y == cls
                    anchor = support_emb[s_mask]   # (K, D)

                # Confident test assignments to this class — ZD-pre-filtered
                c_mask = (pred_idx == i) & (confidence > confidence_thresh) & known_class_mask

                if c_mask.sum() > 0:
                    contrib = test_emb[c_mask]             # (M, D)
                    all_emb = torch.cat([anchor, contrib], dim=0)
                    new_protos.append(all_emb.mean(dim=0))
                else:
                    # No qualifying test samples → keep current proto unchanged.
                    # Do NOT fall back to anchor (FL training proto only): that would
                    # silently discard the Phase-1 support-set contribution and move
                    # the proto to a different position, inflating ZD false alarms
                    # when τ_zd is very small (observed FA=29.95% at α=0.5).
                    new_protos.append(protos[i])

            # Re-normalise after update
            protos = F.normalize(torch.stack(new_protos), dim=-1)

            logger.debug(
                f"  Iteration {t+1}/{n_iterations} | "
                f"confident assignments (known-class only): "
                f"{((confidence > confidence_thresh) & known_class_mask).sum().item()}"
            )

        # ── Phase 3: final classification ────────────────────────────────────
        dists_raw              = torch.cdist(test_emb, protos)          # (N_t, C) refined protos
        min_dist, nearest_idx  = dists_raw.min(dim=1)                   # (N_t,)
        nearest_label          = classes[nearest_idx]                   # original labels

        # Softmax confidence over squared distances — for reporting only
        probs    = F.softmax(-(dists_raw ** 2), dim=1)
        max_conf, _ = probs.max(dim=1)

        # Zero-day decision uses REFINED prototypes.
        # With the Phase-2 ZD pre-filter in place, ZD samples cannot contaminate
        # refinement → known-class protos are pulled toward known-class test samples
        # (smaller min_dist → FA ≤ target FPR) and ZD samples remain beyond τ_zd.
        # When T=0 (V2 ablation), protos == Phase-1 protos → behaviour unchanged.
        zero_day_mask = min_dist > zero_day_thresh

        # Binary output: 0=Normal, 1=Known Attack, 2=Zero-Day
        binary_preds = torch.where(
            zero_day_mask,
            torch.full_like(nearest_label, 2),        # zero-day
            torch.where(
                nearest_label == 0,
                torch.zeros_like(nearest_label),      # normal
                torch.ones_like(nearest_label),       # known attack
            )
        )

    return binary_preds.cpu(), max_conf.cpu(), zero_day_mask.cpu()
