"""
Federated Transductive Prototypical Network — Entry Point
==========================================================
Run with:
    python main_proto.py

Pipeline:
  1. Load & preprocess UNSW-NB15  (self-contained, multiclass labels preserved)
  2. Split into non-IID client shards (Dirichlet)
  3. Federated training (FedProto rounds)
  4. Build inference support set from test data (k-shot per known class)
  5. Auto-calibrate zero-day threshold τ from labeled training data
  6. Transductive inference + zero-day detection
  7. Evaluate and report
"""

import logging
import random
import sys
import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, matthews_corrcoef,
    confusion_matrix,
)

# ── Config & new modules (no old code touched) ────────────────────────────────
from config_proto import ProtoConfig, proto_config as cfg
from models.proto_transductive_model import (
    ProtoEncoder,
    create_proto_episodes,
    compute_prototypes,
    transductive_inference,
)
from coordinators.fedproto_coordinator import FedProtoClient, FedProtoCoordinator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING  (self-contained — no dependency on old preprocessor)
# ─────────────────────────────────────────────────────────────────────────────

_CATEGORICAL_COLS = ['proto', 'service', 'state']
_DROP_COLS        = ['id', 'label', 'attack_cat']   # attack_cat → y separately


def load_and_preprocess_data(
    train_path: str,
    test_path:  str,
    attack_types: dict,
    sequence_length: int,
    stride: int,
    seed: int = 42,
):
    """
    Load UNSW-NB15 CSVs, encode, scale, create sequences.

    Steps:
      1. Read train + test CSVs.
      2. Map attack_cat → multiclass label (0-9).
      3. Label-encode categorical columns (proto, service, state).
         Encoder fitted on train, applied to both splits.
      4. StandardScaler on numeric feature columns.
      5. Sliding-window sequences  (seq_len, stride).

    Returns:
        X_train : torch.FloatTensor  (N_tr, seq_len, input_dim)
        y_train : torch.LongTensor   (N_tr,)  — multiclass labels 0-9
        X_test  : torch.FloatTensor  (N_te, seq_len, input_dim)
        y_test  : torch.LongTensor   (N_te,)  — multiclass labels 0-9
        input_dim : int
    """
    logger.info(f"  Reading {train_path} ...")
    tr = pd.read_csv(train_path)
    logger.info(f"  Reading {test_path} ...")
    te = pd.read_csv(test_path)

    # ── Map attack category → multiclass label ──────────────────────────────
    tr['y'] = tr['attack_cat'].map(attack_types).fillna(0).astype(int)
    te['y'] = te['attack_cat'].map(attack_types).fillna(0).astype(int)

    # ── Label-encode categorical feature columns ─────────────────────────────
    encoders = {}
    for col in _CATEGORICAL_COLS:
        le = LabelEncoder()
        le.fit(pd.concat([tr[col], te[col]], ignore_index=True).astype(str))
        tr[col] = le.transform(tr[col].astype(str))
        te[col] = le.transform(te[col].astype(str))
        encoders[col] = le

    # ── Feature matrix  (drop id, label, attack_cat; keep 'y' separate) ─────
    feature_cols = [c for c in tr.columns if c not in _DROP_COLS + ['y']]
    X_tr_raw = tr[feature_cols].values.astype(np.float32)
    X_te_raw = te[feature_cols].values.astype(np.float32)
    y_tr     = tr['y'].values
    y_te     = te['y'].values

    # ── StandardScaler fitted on train ───────────────────────────────────────
    scaler   = StandardScaler()
    X_tr_raw = scaler.fit_transform(X_tr_raw)
    X_te_raw = scaler.transform(X_te_raw)

    input_dim = X_tr_raw.shape[1]
    logger.info(f"  Features after encoding: {input_dim}")

    # ── Sliding-window sequences ──────────────────────────────────────────────
    # NOTE on sort-by-class: sorting training data by class before sequencing
    # creates pure windows during training but introduces a train→test domain
    # gap: encoder trained on "30 pure Shellcode rows" sees "29 Exploits + 1
    # Shellcode" at test time → maps Analysis/minority to high-confidence known
    # classes → ZD detection collapses.  Use consistent (unsorted) sequences
    # for both splits; address minority-class quality via FL prototype aggregation
    # from training data (many samples, high quality) rather than noisy test
    # support set.
    def make_sequences(X_flat, y_flat, seq_len, stride_):
        seqs, labels = [], []
        for i in range(0, len(X_flat) - seq_len + 1, stride_):
            seqs.append(X_flat[i: i + seq_len])
            labels.append(y_flat[i + seq_len - 1])   # label of last timestep
        return (
            torch.FloatTensor(np.array(seqs)),
            torch.LongTensor(np.array(labels)),
        )

    logger.info(f"  Creating sequences (len={sequence_length}, stride={stride}) ...")
    X_train, y_train = make_sequences(X_tr_raw, y_tr, sequence_length, stride)
    X_test,  y_test  = make_sequences(X_te_raw, y_te, sequence_length, stride)

    logger.info(f"  Train  : {X_train.shape} | labels {dict(zip(*torch.unique(y_train, return_counts=True)))}")
    logger.info(f"  Test   : {X_test.shape}  | labels {dict(zip(*torch.unique(y_test,  return_counts=True)))}")

    return X_train, y_train, X_test, y_test, input_dim


# ─────────────────────────────────────────────────────────────────────────────
# DATA HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def split_clients_dirichlet(
    data_x: torch.Tensor,
    data_y: torch.Tensor,
    n_clients: int,
    alpha: float,
    zero_day_label: int,
    seed: int = 42,
):
    """
    Dirichlet non-IID split across clients.
    Zero-day samples are removed from all shards (test-only by design).
    """
    rng = np.random.default_rng(seed)

    # Remove zero-day from training shards
    keep_mask = data_y != zero_day_label
    data_x    = data_x[keep_mask]
    data_y    = data_y[keep_mask]

    labels   = data_y.numpy()
    classes  = np.unique(labels)

    client_indices = [[] for _ in range(n_clients)]
    for cls in classes:
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(alpha=np.full(n_clients, alpha))
        splits = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
        for c, chunk in enumerate(np.split(cls_idx, splits)):
            client_indices[c].extend(chunk.tolist())

    shards = []
    for c in range(n_clients):
        idx = torch.tensor(client_indices[c], dtype=torch.long)
        shards.append((data_x[idx], data_y[idx]))
        logger.info(
            f"  Client {c}: {len(idx)} samples | "
            f"classes {data_y[idx].unique().tolist()}"
        )
    return shards


def build_support_set(
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    k_shot: int,
    known_labels: list,
    seed: int = 42,
):
    """
    Sample k labeled examples per known class from the test set to form the
    inference support set.  Sampled indices are excluded from the query set.
    """
    torch.manual_seed(seed)
    support_x, support_y = [], []
    used_indices = []

    for lbl in known_labels:
        mask = (test_y == lbl).nonzero(as_tuple=True)[0]
        if len(mask) == 0:
            logger.warning(f"Class {lbl} has 0 test samples — skipping from support set.")
            continue
        if len(mask) < k_shot:
            logger.warning(
                f"Class {lbl} has only {len(mask)} test samples "
                f"(need {k_shot}). Using all."
            )
            chosen = mask
        else:
            perm   = mask[torch.randperm(len(mask))]
            chosen = perm[:k_shot]

        support_x.append(test_x[chosen])
        support_y.append(test_y[chosen])
        used_indices.extend(chosen.tolist())

    support_x = torch.cat(support_x, dim=0)
    support_y = torch.cat(support_y, dim=0)

    all_idx   = set(range(len(test_y)))
    query_idx = torch.tensor(
        sorted(all_idx - set(used_indices)), dtype=torch.long
    )
    query_x = test_x[query_idx]
    query_y = test_y[query_idx]

    logger.info(f"Support set : {len(support_y)} samples "
                f"({k_shot}-shot × {len(known_labels)} classes)")
    logger.info(f"Query  set  : {len(query_y)} samples (unlabeled during inference)")
    return support_x, support_y, query_x, query_y, query_idx


# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def calibrate_thresholds(
    shards:          list,
    support_x:       torch.Tensor,
    support_y:       torch.Tensor,
    encoder:         ProtoEncoder,
    target_fpr:      float = 0.05,
    max_samples:     int   = 5000,
    seed:            int   = 42,
    init_prototypes: dict  = None,
):
    """
    Calibrate BOTH zero-day threshold (τ_zd) and transductive confidence
    threshold (τ_conf) from labeled training data.

    Calibration strategy:
      1. Pool training shards (known classes only), subsample for speed.
      2. Build initial prototypes — from FL training prototypes if provided
         (high quality, many samples), otherwise from support_x/support_y.
      3. Compute max-softmax confidence for each training sample.
      4. τ_zd   = target_fpr-th percentile  (≤ target_fpr known samples flagged)
         τ_conf = 65th percentile           (top 35% most confident included
                                             in prototype updates)

    Returns:
        tau_zd   : float  — zero-day threshold
        tau_conf : float  — transductive confidence threshold
        percentiles : dict — confidence distribution statistics
    """
    encoder.eval()
    device    = next(encoder.parameters()).device
    use_amp   = device.type == 'cuda'
    amp_dtype = (torch.bfloat16
                 if (use_amp and torch.cuda.is_bf16_supported())
                 else torch.float16)

    # Pool training data (all known classes, no zero-day by construction)
    all_x = torch.cat([s[0] for s in shards], dim=0)

    if len(all_x) > max_samples:
        torch.manual_seed(seed)
        idx   = torch.randperm(len(all_x))[:max_samples]
        all_x = all_x[idx]

    # Build prototypes for calibration
    with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
        if init_prototypes is not None:
            # Use FL training prototypes — same space as will be used at inference
            classes_list = sorted(init_prototypes.keys())
            proto_list   = [F.normalize(init_prototypes[c].to(device), dim=-1)
                            for c in classes_list]
            protos       = torch.stack(proto_list).float()   # (C, D) in FP32
        else:
            # Fall back to support-set prototypes
            support_emb = encoder(support_x.to(device)).float()
            protos, _   = compute_prototypes(support_emb, support_y.to(device))

    # Confidence of each training sample (batched for memory efficiency)
    conf_list = []
    for i in range(0, len(all_x), 512):
        batch = all_x[i:i + 512].to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
            emb = encoder(batch).float()
        d   = torch.cdist(emb, protos) ** 2
        p   = F.softmax(-d, dim=1)
        conf_list.append(p.max(dim=1).values.cpu())
    conf = torch.cat(conf_list)

    tau_zd   = float(torch.quantile(conf, target_fpr).item())
    tau_conf = float(torch.quantile(conf, 0.65).item())   # top-35% included

    percentiles = {
        'p05':  float(torch.quantile(conf, 0.05).item()),
        'p25':  float(torch.quantile(conf, 0.25).item()),
        'p50':  float(torch.quantile(conf, 0.50).item()),
        'p65':  float(torch.quantile(conf, 0.65).item()),
        'p75':  float(torch.quantile(conf, 0.75).item()),
        'p95':  float(torch.quantile(conf, 0.95).item()),
        'mean': float(conf.mean().item()),
    }

    logger.info(f"  Known-class confidence distribution (N={len(conf)}):")
    logger.info(
        f"    p05={percentiles['p05']:.4f}  p25={percentiles['p25']:.4f}  "
        f"p50={percentiles['p50']:.4f}  p75={percentiles['p75']:.4f}  "
        f"p95={percentiles['p95']:.4f}  mean={percentiles['mean']:.4f}"
    )
    logger.info(
        f"  τ_zd   = {tau_zd:.4f}  "
        f"(≤{target_fpr:.0%} of training samples flagged as zero-day)"
    )
    logger.info(
        f"  τ_conf = {tau_conf:.4f}  "
        f"(top-35% most confident training samples included in proto updates)"
    )

    return tau_zd, tau_conf, percentiles


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    preds:         torch.Tensor,   # 0=Normal, 1=Known Attack, 2=Zero-Day
    confidences:   torch.Tensor,
    zero_day_mask: torch.Tensor,
    true_y:        torch.Tensor,   # original multiclass UNSW-NB15 labels
    zero_day_label: int,
):
    """
    Compute binary + zero-day specific metrics.

    Binary ground truth:
        0 → Normal  |  ≥1 → any attack (known or zero-day)
    """
    p  = preds.numpy()
    c  = true_y.numpy()

    gt_binary = (c != 0).astype(int)
    pd_binary  = (p != 0).astype(int)   # zero-day pred counted as attack

    gt_zd = (c == zero_day_label)
    pd_zd = zero_day_mask.numpy()

    results = {}

    # ── Binary metrics ────────────────────────────────────────────────────────
    results['overall_accuracy'] = accuracy_score(gt_binary, pd_binary)
    results['precision']        = precision_score(gt_binary, pd_binary, zero_division=0)
    results['recall']           = recall_score(gt_binary, pd_binary, zero_division=0)
    results['f1']               = f1_score(gt_binary, pd_binary, zero_division=0)
    results['mcc']              = matthews_corrcoef(gt_binary, pd_binary)
    results['confusion_matrix'] = confusion_matrix(gt_binary, pd_binary).tolist()

    # ── Zero-day specific ─────────────────────────────────────────────────────
    if gt_zd.sum() > 0:
        results['zero_day_detection_rate'] = float(
            (pd_zd & gt_zd).sum() / gt_zd.sum()
        )
        results['zero_day_false_alarm']    = float(
            (pd_zd & ~gt_zd).sum() / (~gt_zd).sum()
        ) if (~gt_zd).sum() > 0 else 0.0
        results['zero_day_precision']      = precision_score(
            gt_zd.astype(int), pd_zd.astype(int), zero_division=0
        )
        results['zero_day_f1']             = f1_score(
            gt_zd.astype(int), pd_zd.astype(int), zero_division=0
        )
    else:
        results['zero_day_detection_rate'] = None
        results['zero_day_false_alarm']    = None
        results['zero_day_precision']      = None
        results['zero_day_f1']             = None

    # ── Normal traffic ────────────────────────────────────────────────────────
    normal_mask = (c == 0)
    results['normal_accuracy'] = (
        float((pd_binary[normal_mask] == 0).sum() / normal_mask.sum())
        if normal_mask.sum() > 0 else None
    )

    # ── Known attack recall ───────────────────────────────────────────────────
    known_attack_mask = (c != 0) & (c != zero_day_label)
    results['known_attack_recall'] = (
        float((pd_binary[known_attack_mask] == 1).sum() / known_attack_mask.sum())
        if known_attack_mask.sum() > 0 else None
    )

    # ── Confidence stats ──────────────────────────────────────────────────────
    results['mean_confidence'] = float(confidences.mean().item())
    results['n_zero_day_pred'] = int(pd_zd.sum())
    results['n_test_samples']  = len(p)

    return results


def print_results(results: dict, label: str = ""):
    sep = "─" * 55
    print(f"\n{sep}")
    print(f"  RESULTS {label}")
    print(sep)
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"  Overall Accuracy       : {fmt(results['overall_accuracy'])}")
    print(f"  Precision              : {fmt(results['precision'])}")
    print(f"  Recall                 : {fmt(results['recall'])}")
    print(f"  F1-Score               : {fmt(results['f1'])}")
    print(f"  MCC                    : {fmt(results['mcc'], pct=False)}")
    print(f"  Normal Accuracy        : {fmt(results['normal_accuracy'])}")
    print(f"  Known Attack Recall    : {fmt(results['known_attack_recall'])}")
    print(f"  Zero-Day Detection     : {fmt(results['zero_day_detection_rate'])}")
    print(f"  Zero-Day False Alarm   : {fmt(results['zero_day_false_alarm'])}")
    print(f"  Zero-Day Precision     : {fmt(results['zero_day_precision'])}")
    print(f"  Mean Confidence        : {fmt(results['mean_confidence'], pct=False)}")
    print(f"  # Zero-Day Predicted   : {results['n_zero_day_pred']}")
    print(f"  # Test Samples         : {results['n_test_samples']}")
    cm = results.get('confusion_matrix')
    if cm:
        print(f"\n  Confusion Matrix (Binary: Normal vs Attack):")
        print(f"    Predicted →     Normal   Attack")
        print(f"    Normal        {cm[0][0]:6d}   {cm[0][1]:6d}")
        print(f"    Attack        {cm[1][0]:6d}   {cm[1][1]:6d}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(cfg.seed)
    logger.info("=" * 60)
    logger.info("  Federated Transductive Prototypical Network")
    logger.info(f"  Zero-Day Attack : {cfg.zero_day_attack} (label={cfg.zero_day_label})")
    logger.info(f"  Device          : {cfg.device}")
    logger.info("=" * 60)

    # ── 1. Preprocess data ────────────────────────────────────────────────────
    logger.info("\n[1/5] Loading and preprocessing UNSW-NB15 ...")
    X_train, y_train, X_test, y_test, input_dim = load_and_preprocess_data(
        train_path      = cfg.data_path,
        test_path       = cfg.test_path,
        attack_types    = cfg.attack_types,
        sequence_length = cfg.sequence_length,
        stride          = cfg.sequence_stride,
        seed            = cfg.seed,
    )

    # Dynamically update config with actual input_dim (in case it differs from default)
    if input_dim != cfg.input_dim:
        logger.warning(
            f"Actual input_dim={input_dim} differs from cfg.input_dim={cfg.input_dim}. "
            f"Using actual value."
        )
        cfg.input_dim = input_dim

    logger.info(f"Train : {X_train.shape}  |  Test : {X_test.shape}")

    # ── 2. Non-IID client shards ──────────────────────────────────────────────
    logger.info(f"\n[2/5] Splitting into {cfg.num_clients} non-IID client shards "
                f"(Dirichlet α={cfg.dirichlet_alpha}) ...")
    shards = split_clients_dirichlet(
        X_train, y_train,
        n_clients      = cfg.num_clients,
        alpha          = cfg.dirichlet_alpha,
        zero_day_label = cfg.zero_day_label,
        seed           = cfg.seed,
    )

    clients = [
        FedProtoClient(
            client_id = i,
            data_x    = sx,
            data_y    = sy,
            config    = cfg,
        )
        for i, (sx, sy) in enumerate(shards)
    ]

    # ── 3. Federated training ─────────────────────────────────────────────────
    logger.info(f"\n[3/5] Federated training "
                f"({cfg.num_rounds} rounds × {cfg.num_clients} clients × "
                f"{cfg.meta_epochs} epochs) ...")
    coordinator = FedProtoCoordinator(clients=clients, config=cfg)
    history     = coordinator.run()

    encoder       = coordinator.get_global_encoder()
    global_protos = coordinator.get_global_prototypes()
    logger.info(f"\nGlobal prototypes available for classes: "
                f"{sorted(global_protos.keys())}")

    # JIT-compile encoder for faster inference (PyTorch 2.0+ only).
    # One-time compilation cost is paid here; subsequent forward passes
    # benefit from kernel fusion and graph optimization (~20-40% speedup).
    if cfg.compile_model and hasattr(torch, 'compile'):
        logger.info("Compiling encoder with torch.compile ...")
        encoder = torch.compile(encoder)

    # ── 4. Build inference support set ───────────────────────────────────────
    logger.info(f"\n[4/6] Building {cfg.inference_k_shot}-shot support set "
                f"from test data ...")
    support_x, support_y, query_x, query_y, query_idx = build_support_set(
        X_test, y_test,
        k_shot       = cfg.inference_k_shot,
        known_labels = cfg.training_labels,
        seed         = cfg.seed,
    )

    # ── 5. Calibrate thresholds ───────────────────────────────────────────────
    calib_percentiles = None
    if cfg.calibrate_thresh:
        logger.info(
            f"\n[5/6] Calibrating thresholds τ_zd and τ_conf "
            f"(target_fpr={cfg.calibrate_target_fpr:.0%}, "
            f"max_calib_samples={cfg.calibrate_max_samples}) ..."
        )
        zero_day_thresh, trans_conf_thresh, calib_percentiles = calibrate_thresholds(
            shards           = shards,
            support_x        = support_x,
            support_y        = support_y,
            encoder          = encoder,
            target_fpr       = cfg.calibrate_target_fpr,
            max_samples      = cfg.calibrate_max_samples,
            seed             = cfg.seed,
            init_prototypes  = global_protos if global_protos else None,
        )
        logger.info(
            f"  Calibrated τ_zd={zero_day_thresh:.4f}  "
            f"τ_conf={trans_conf_thresh:.4f}  "
            f"(config defaults: τ_zd={cfg.zero_day_thresh:.4f}  "
            f"τ_conf={cfg.trans_confidence_thresh:.4f})"
        )
    else:
        zero_day_thresh    = cfg.zero_day_thresh
        trans_conf_thresh  = cfg.trans_confidence_thresh
        logger.info(
            f"\n[5/6] Using fixed thresholds: "
            f"τ_zd={zero_day_thresh}  τ_conf={trans_conf_thresh}"
        )

    # ── 6. Transductive inference ─────────────────────────────────────────────
    logger.info(f"\n[6/6] Transductive inference "
                f"(T={cfg.trans_iterations} iterations, "
                f"τ_conf={trans_conf_thresh:.4f}, "
                f"τ_zd={zero_day_thresh:.4f}) ...")

    preds, confidences, zero_day_mask = transductive_inference(
        support_x         = support_x,
        support_y         = support_y,
        test_x            = query_x,
        encoder           = encoder,
        n_iterations      = cfg.trans_iterations,
        confidence_thresh = trans_conf_thresh,
        zero_day_thresh   = zero_day_thresh,
        init_prototypes   = global_protos if global_protos else None,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = evaluate(
        preds          = preds,
        confidences    = confidences,
        zero_day_mask  = zero_day_mask,
        true_y         = query_y,
        zero_day_label = cfg.zero_day_label,
    )

    print_results(results, label="— Federated Transductive Prototypical Network")

    # ── Save results ──────────────────────────────────────────────────────────
    os.makedirs("performance_plots", exist_ok=True)
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"performance_plots/proto_results_{timestamp}.json"
    with open(results_path, "w") as f:
        json.dump({
            'config': {
                'n_way': cfg.n_way, 'k_shot': cfg.k_shot,
                'num_rounds': cfg.num_rounds, 'num_clients': cfg.num_clients,
                'meta_epochs': cfg.meta_epochs, 'dirichlet_alpha': cfg.dirichlet_alpha,
                'zero_day_attack': cfg.zero_day_attack,
                'trans_iterations': cfg.trans_iterations,
                'tau_zd_used':   zero_day_thresh,
                'tau_conf_used': trans_conf_thresh,
                'tau_zd_config':   cfg.zero_day_thresh,
                'tau_conf_config': cfg.trans_confidence_thresh,
                'calibrated': cfg.calibrate_thresh,
                'input_dim': input_dim,
            },
            'calib_confidence_percentiles': calib_percentiles,
            'results': results,
            'history': history,
        }, f, indent=2)
    logger.info(f"\nResults saved → {results_path}")

    return results


if __name__ == "__main__":
    main()
