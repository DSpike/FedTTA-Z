"""
ablation_kshot.py
=================
Inference K-shot ablation study for FedProto.

Strategy:
  1.  Run full FL training ONCE (identical to main_proto.py).
  2.  For each inference_k_shot in K_SHOT_VALUES:
        a.  Build a new support set (k-shot per known class from test data).
        b.  Re-calibrate τ_zd and τ_conf (same training shards, new support set).
        c.  Run transductive inference.
        d.  Evaluate and save results.
  3.  Print a comparison table.
  4.  Save one JSON per k-shot and regenerate the Excel workbook.

Run:
    python ablation_kshot.py
"""

import logging
import random
import sys
import os
import json
from datetime import datetime

import numpy as np
import torch
import torch._dynamo

torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True

# ── Reuse helpers from main_proto.py ─────────────────────────────────────────
from config_proto import ProtoConfig, proto_config as cfg
from data_loaders.toniot_loader import load_toniot_data
from data_loaders.botiot_loader import load_botiot_data
from models.proto_transductive_model import transductive_inference
from coordinators.fedproto_coordinator import FedProtoClient, FedProtoCoordinator

# Import helpers that are defined in main_proto — they are pure functions so
# importing them directly is safe and avoids code duplication.
from main_proto import (
    set_seed,
    load_and_preprocess_data,
    split_clients_dirichlet,
    split_clients_iid,
    build_support_set,
    calibrate_thresholds,
    evaluate,
    print_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ABLATION SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
K_SHOT_VALUES = [1, 5, 10, 20]   # inference_k_shot values to sweep
RESULT_DIR    = "performance_plots"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def save_result(k_shot: int, results: dict, zero_day_thresh: float,
                trans_conf_thresh: float, calib_percentiles: dict,
                history: list, input_dim: int,
                query_size: int = None) -> str:
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_kshot{k_shot}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"  : "inference_k_shot",
            "config": {
                "dataset"              : cfg.dataset,
                "n_way"                : cfg.n_way,
                "k_shot"               : cfg.k_shot,
                "num_rounds"           : cfg.num_rounds,
                "num_clients"          : cfg.num_clients,
                "meta_epochs"          : cfg.meta_epochs,
                "dirichlet_alpha"      : cfg.dirichlet_alpha,
                "zero_day_attack"      : cfg.zero_day_attack,
                "trans_iterations"     : cfg.trans_iterations,
                "tau_zd_used"          : zero_day_thresh,
                "tau_conf_used"        : trans_conf_thresh,
                "tau_zd_config"        : cfg.zero_day_thresh,
                "tau_conf_config"      : cfg.trans_confidence_thresh,
                "calibrated"           : cfg.calibrate_thresh,
                "calibrate_target_fpr" : cfg.calibrate_target_fpr,
                "inference_k_shot"     : k_shot,
                "inference_query_size" : query_size,
                "sequence_length"      : cfg.sequence_length,
                "n_episodes"           : cfg.n_episodes,
                "learning_rate"        : cfg.learning_rate,
                "input_dim"            : input_dim,
            },
            "calib_confidence_percentiles": calib_percentiles,
            "results": results,
            "history": history,
        }, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def subsample_support(
    support_pool_x: torch.Tensor,
    support_pool_y: torch.Tensor,
    k_shot: int,
    known_labels: list,
    seed: int = 42,
):
    """
    Sample k examples per class from a pre-built support pool.
    The pool is reserved once before the k sweep so the query set
    remains identical across all k values — a clean single-variable ablation.
    """
    gen = torch.Generator()
    gen.manual_seed(seed)
    support_x, support_y = [], []
    for lbl in known_labels:
        mask = (support_pool_y == lbl).nonzero(as_tuple=True)[0]
        if len(mask) == 0:
            logger.warning(f"Class {lbl} has 0 samples in support pool — skipping.")
            continue
        k = min(k_shot, len(mask))
        perm   = mask[torch.randperm(len(mask), generator=gen)]
        chosen = perm[:k]
        support_x.append(support_pool_x[chosen])
        support_y.append(support_pool_y[chosen])
    return torch.cat(support_x, dim=0), torch.cat(support_y, dim=0)


def print_comparison_table(sweep_results: list):
    """Print a side-by-side table of all k-shot results."""
    sep  = "─" * 85
    fmt  = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*85}")
    print(f"  ABLATION: Inference K-shot Sensitivity")
    print(f"{'═'*85}")
    header = f"  {'K-shot':>8}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    header += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}"
    print(header)
    print(sep)
    for r in sweep_results:
        res = r["results"]
        row = (
            f"  {r['k_shot']:>8}  "
            f"{fmt(res['overall_accuracy']):>10}  "
            f"{fmt(res['precision']):>10}  "
            f"{fmt(res['recall']):>10}  "
            f"{fmt(res['f1']):>8}  "
            f"{fmt(res['zero_day_detection_rate']):>8}  "
            f"{fmt(res['zero_day_false_alarm']):>8}"
        )
        marker = " ← default" if r['k_shot'] == cfg.inference_k_shot else ""
        print(row + marker)
    print(f"{'═'*85}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(cfg.seed)
    logger.info("=" * 60)
    logger.info("  FedProto — Inference K-shot Ablation")
    logger.info(f"  K-shot sweep : {K_SHOT_VALUES}")
    logger.info(f"  Device       : {cfg.device}")
    logger.info("=" * 60)

    # ── 1. Load & preprocess data ─────────────────────────────────────────────
    if cfg.dataset == 'toniot':
        logger.info("\n[1/3] Loading and preprocessing TON IoT ...")
        X_train, y_train, X_test, y_test, input_dim = load_toniot_data(
            data_path       = cfg.toniot_path,
            attack_types    = cfg.attack_types,
            sequence_length = cfg.sequence_length,
            stride          = cfg.sequence_stride,
            seed            = cfg.seed,
        )
    elif cfg.dataset == 'botiot':
        logger.info("\n[1/3] Loading and preprocessing BoT-IoT (10-best feature mode) ...")
        X_train, y_train, X_test, y_test, input_dim = load_botiot_data(
            mode                     = '10best',
            data_path                = cfg.botiot_path,
            attack_types             = cfg.attack_types,
            sequence_length          = cfg.sequence_length,
            stride                   = cfg.sequence_stride,
            seed                     = cfg.seed,
            max_samples_per_majority = cfg.botiot_max_samples_per_majority,
            max_zeroday_samples      = cfg.botiot_max_samples_per_majority,
            zero_day_labels          = cfg.zero_day_labels_set,
        )
    else:
        logger.info("\n[1/3] Loading and preprocessing UNSW-NB15 ...")
        X_train, y_train, X_test, y_test, input_dim = load_and_preprocess_data(
            train_path      = cfg.data_path,
            test_path       = cfg.test_path,
            attack_types    = cfg.attack_types,
            sequence_length = cfg.sequence_length,
            stride          = cfg.sequence_stride,
            seed            = cfg.seed,
        )

    if input_dim != cfg.input_dim:
        logger.warning(f"Actual input_dim={input_dim} differs from cfg default; updating.")
        cfg.input_dim = input_dim

    # ── 2. Client shards (IID or non-IID) ──────────────────────────────────────
    dist = getattr(cfg, 'data_distribution', 'non_iid')
    if dist == 'iid':
        logger.info(f"\n[2/3] Splitting into {cfg.num_clients} IID shards (stratified) ...")
        shards = split_clients_iid(
            X_train, y_train,
            n_clients      = cfg.num_clients,
            zero_day_label = cfg.zero_day_label,
            seed           = cfg.seed,
        )
    else:
        logger.info(f"\n[2/3] Splitting into {cfg.num_clients} non-IID shards "
                    f"(Dirichlet α={cfg.dirichlet_alpha}) ...")
        shards = split_clients_dirichlet(
            X_train, y_train,
            n_clients      = cfg.num_clients,
            alpha          = cfg.dirichlet_alpha,
            zero_day_label = cfg.zero_day_label,
            seed           = cfg.seed,
        )

    clients = [
        FedProtoClient(client_id=i, data_x=sx, data_y=sy, config=cfg)
        for i, (sx, sy) in enumerate(shards)
    ]

    # ── 3. Single FL training run ─────────────────────────────────────────────
    logger.info(f"\n[3/3] Federated training "
                f"({cfg.num_rounds} rounds × {cfg.num_clients} clients × "
                f"{cfg.meta_epochs} epochs) — trained ONCE, shared across all k-shot runs ...")
    coordinator   = FedProtoCoordinator(clients=clients, config=cfg)
    history       = coordinator.run()
    encoder       = coordinator.get_global_encoder()
    global_protos = coordinator.get_global_prototypes()
    logger.info(f"\nGlobal prototypes for classes: {sorted(global_protos.keys())}")
    logger.info("\n" + "─" * 60)
    logger.info("  Training complete.  Starting k-shot sweep ...")
    logger.info("─" * 60)

    # ── 4. Pre-fix query pool (before k sweep) ────────────────────────────────
    # Reserve max(K_SHOT_VALUES) samples per known class as the support pool.
    # Everything else becomes the fixed query set — identical across all k values.
    # This ensures only k varies in the ablation (clean single-variable experiment).
    _max_k = max(K_SHOT_VALUES)
    logger.info(f"\n[4/4] Pre-fixing query pool (max k={_max_k} reserved per class) ...")
    support_pool_x, support_pool_y, fixed_query_x, fixed_query_y, _ = build_support_set(
        X_test, y_test,
        k_shot       = _max_k,
        known_labels = cfg.training_labels,
        seed         = cfg.seed,
    )
    logger.info(f"  Fixed query pool : {len(fixed_query_y)} samples "
                f"(constant across all k; includes zero-day class {cfg.zero_day_label})")
    logger.info(f"  Support pool     : {len(support_pool_y)} samples "
                f"({_max_k}-shot × {len(cfg.training_labels)} classes)")
    logger.info(f"  Protocol         : query pre-fixed before k sweep; "
                f"support subsampled from pool for each k; support ≠ query (no leakage).")

    # ── 5. K-shot sweep ───────────────────────────────────────────────────────
    sweep_results = []

    for k in K_SHOT_VALUES:
        logger.info(f"\n{'━'*60}")
        logger.info(f"  K-shot = {k}")
        logger.info(f"{'━'*60}")

        # 5a. Subsample k per class from the pre-fixed support pool
        logger.info(f"  Subsampling {k}-shot support from pool ...")
        support_x, support_y = subsample_support(
            support_pool_x, support_pool_y,
            k_shot       = k,
            known_labels = cfg.training_labels,
            seed         = cfg.seed,
        )
        query_x = fixed_query_x
        query_y = fixed_query_y

        # 5b. Calibrate thresholds
        calib_percentiles = None
        if cfg.calibrate_thresh:
            logger.info(f"  Calibrating τ_zd (target_fpr={cfg.calibrate_target_fpr:.0%}) ...")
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
        else:
            zero_day_thresh   = cfg.zero_day_thresh
            trans_conf_thresh = cfg.trans_confidence_thresh

        # 5c. Transductive inference
        logger.info(f"  Running transductive inference (T={cfg.trans_iterations}) ...")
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

        # 5d. Evaluate
        results = evaluate(
            preds               = preds,
            confidences         = confidences,
            zero_day_mask       = zero_day_mask,
            true_y              = query_y,
            zero_day_labels_set = cfg.zero_day_labels_set,
        )

        print_results(results, label=f"— {k}-shot inference")

        # 5e. Save
        save_result(
            k_shot            = k,
            results           = results,
            zero_day_thresh   = zero_day_thresh,
            trans_conf_thresh = trans_conf_thresh,
            calib_percentiles = calib_percentiles,
            history           = history,
            input_dim         = input_dim,
            query_size        = len(query_y),
        )

        sweep_results.append({"k_shot": k, "results": results,
                               "tau_zd": zero_day_thresh})

    # ── 5. Summary table ──────────────────────────────────────────────────────
    print_comparison_table(sweep_results)

    # ── 6. Regenerate Excel workbook ──────────────────────────────────────────
    logger.info("Regenerating Excel workbook ...")
    try:
        from generate_excel import main as gen_excel
        gen_excel()
    except Exception as exc:
        logger.warning(f"Excel generation skipped: {exc}")


if __name__ == "__main__":
    main()
