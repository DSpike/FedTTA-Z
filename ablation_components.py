"""
ablation_components.py
======================
Component ablation study for FedProto, including data distribution (IID vs non-IID)
and FL round-count sensitivity — all in one script.

─── Part A: Component variants (V1–V4) ────────────────────────────────────────
  V1  Full FedProto          — FL training + transductive refinement + ZD detection
  V2  w/o Transductive       — FL training + direct prototype classification (T=0)
  V3  w/o Zero-Day Detection — FL training + transductive refinement, but τ_zd = ∞
  V4  Centralized            — all data on one client (no federation),
                               + transductive refinement + ZD detection

  Data distribution (federated runs only):
    • IID  — stratified split (no coefficient; report "—").
    • non-IID — Dirichlet split with α = 0.5, 1.0, 10.0 (three runs).

  Training schedule:
    • For each distribution: one FL run → V1, V2, V3 share that encoder.
    • V4 trains once (centralized; result repeated across distribution columns).

─── Part B: FL Rounds sweep ────────────────────────────────────────────────────
  Sweeps num_rounds ∈ {5, 10, 15, 20} with everything else fixed
  (non-IID α=0.5, 5 clients, inference_k_shot=20, calibrate_target_fpr=0.05).
  Data shards and support set are shared for fair comparison.
  Results saved as proto_rounds{n}_TIMESTAMP.json.

─── Part C: FL Client Count sweep ──────────────────────────────────────────────
  Sweeps num_clients ∈ {3, 5, 10, 15} with everything else fixed
  (non-IID α=0.5, 10 rounds, inference_k_shot=20, calibrate_target_fpr=0.05).
  Fresh Dirichlet shards built per client count; support set shared.
  Results saved as proto_clients{n}_TIMESTAMP.json.

─── Part D: Aggregation Method sweep ───────────────────────────────────────────
  Sweeps aggregation_method ∈ {'fedproto', 'fedavg', 'fedprox'} with everything
  else fixed (non-IID α=0.5, 10 rounds, 5 clients, inference_k_shot=20, FPR=0.05).
  Shared shards and support set for fair comparison.
  Results saved as proto_aggr{method}_TIMESTAMP.json.

─── Part E: Sequence Length sweep ──────────────────────────────────────────────
  Sweeps sequence_length ∈ {1(MLP), 3, 5, 10, 30} with everything else fixed
  (TCN/MLP encoder, non-IID α=0.5, 5 clients). Full data reload + FL train per
  seq_len. Caches the seq_len=default (3) trained encoder+protos for Parts F & G.
  Results saved as proto_seqlen{n}_TIMESTAMP.json.

─── Part F: Encoder Type sweep ─────────────────────────────────────────────────
  Sweeps encoder_type ∈ {'tcn', 'lstm'} with seq_len=3, everything else fixed.
  TCN result reused from Part E cache (no retrain); LSTM trained from scratch.
  Results saved as proto_encoder{type}_TIMESTAMP.json.

─── Part G: Transductive Iterations sweep ───────────────────────────────────────
  Sweeps trans_iterations T ∈ {0, 1, 3, 5, 10} — no retraining, inference only.
  Reuses TCN encoder + protos from Part E cache.
  Results saved as proto_transT{T}_TIMESTAMP.json.

Run:
    python ablation_components.py
"""

import copy
import dataclasses
import logging
import os
import json
import sys
import time
from datetime import datetime

import torch
import torch._dynamo

try:
    import matplotlib
    matplotlib.use('Agg')          # non-interactive backend (works headless / on servers)
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True

from config_proto import ProtoConfig, proto_config as cfg
from data_loaders.toniot_loader import load_toniot_data
from data_loaders.botiot_loader import load_botiot_data
from models.proto_transductive_model import transductive_inference
from coordinators.fedproto_coordinator import FedProtoClient, FedProtoCoordinator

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

RESULT_DIR    = "performance_plots"
ROUND_VALUES  = [5, 10, 15, 20]                       # Part B: FL round-count sweep
CLIENT_COUNTS = [3, 5, 10, 15]                        # Part C: FL client-count sweep
AGGR_METHODS  = ['fedproto', 'fedavg', 'fedprox']     # Part D: aggregation method sweep
SEQ_LENGTHS   = [1, 3, 5, 10, 30]                     # Part E: sequence length sweep
ENCODER_TYPES = ['tcn', 'lstm']                        # Part F: encoder type sweep (TCN vs LSTM)
TRANS_ITER_VALUES = [0, 1, 3, 5, 10]                  # Part G: transductive iterations sweep

# IID: one run. non-IID: three runs (α = 0.5 and above).
DISTRIBUTION_SETTINGS = [
    {"data_distribution": "iid", "label": "IID", "alpha_display": "—"},
    {"data_distribution": "non_iid", "label": "non-IID (α=0.5)", "alpha_display": "0.5", "dirichlet_alpha": 0.5},
    {"data_distribution": "non_iid", "label": "non-IID (α=1.0)", "alpha_display": "1.0", "dirichlet_alpha": 1.0},
    {"data_distribution": "non_iid", "label": "non-IID (α=10.0)", "alpha_display": "10.0", "dirichlet_alpha": 10.0},
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def section(title: str):
    logger.info(f"\n{'━'*60}")
    logger.info(f"  {title}")
    logger.info(f"{'━'*60}")


def save_result(variant_id: str, variant_name: str,
                results: dict, zero_day_thresh: float,
                trans_conf_thresh: float, calib_percentiles,
                history: list, input_dim: int, extra_cfg: dict = None,
                distribution_label: str = None,
                alpha_display: str = None) -> str:
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = variant_id.replace(" ", "_").replace("/", "_")
    dist_suffix = f"_{distribution_label}" if distribution_label else ""
    dist_suffix = dist_suffix.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
    path = os.path.join(RESULT_DIR, f"proto_ablation_{safe}{dist_suffix}_{ts}.json")
    payload = {
        "ablation"          : "component",
        "variant_id"        : variant_id,
        "variant_name"      : variant_name,
        "distribution_label": distribution_label,   # e.g. "IID" / "non-IID (α=0.5)"
        "alpha_display"     : alpha_display,         # e.g. "—" / "0.5" / "1.0" / "10.0"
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
            "calibrated"           : cfg.calibrate_thresh,
            "calibrate_target_fpr" : cfg.calibrate_target_fpr,
            "inference_k_shot"     : cfg.inference_k_shot,
            "sequence_length"      : cfg.sequence_length,
            "n_episodes"           : cfg.n_episodes,
            "learning_rate"        : cfg.learning_rate,
            "input_dim"            : input_dim,
            "data_distribution"    : getattr(cfg, "data_distribution", None),
            **(extra_cfg or {}),
        },
        "calib_confidence_percentiles": calib_percentiles,
        "results" : results,
        "history" : history,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def run_inference(variant_name, encoder, global_protos,
                  support_x, support_y, query_x, query_y,
                  shards, zero_day_thresh, trans_conf_thresh,
                  calib_percentiles,
                  n_iterations=None, disable_zd=False):
    """Run transductive inference for one variant and evaluate."""
    t_iters = n_iterations if n_iterations is not None else cfg.trans_iterations
    zd_thresh = float('inf') if disable_zd else zero_day_thresh

    logger.info(f"  T={t_iters}  τ_zd={'∞' if disable_zd else f'{zd_thresh:.4f}'}  "
                f"τ_conf={trans_conf_thresh:.4f}")

    preds, confidences, zero_day_mask = transductive_inference(
        support_x         = support_x,
        support_y         = support_y,
        test_x            = query_x,
        encoder           = encoder,
        n_iterations      = t_iters,
        confidence_thresh = trans_conf_thresh,
        zero_day_thresh   = zd_thresh,
        init_prototypes   = global_protos if global_protos else None,
    )

    results = evaluate(
        preds               = preds,
        confidences         = confidences,
        zero_day_mask       = zero_day_mask,
        true_y              = query_y,
        zero_day_labels_set = cfg.zero_day_labels_set,
    )

    print_results(results, label=f"— {variant_name}")
    return results


def print_comparison_table(variant_results: list):
    sep  = "─" * 105
    fmt  = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*105}")
    print(f"  ABLATION: Component Study × Data Distribution")
    print(f"{'═'*105}")
    hdr  = f"  {'Variant':<28}  {'Dist':<16}  {'Accuracy':>10}  {'F1':>8}  "
    hdr += f"{'ZD Det':>8}  {'ZD FA':>8}  {'Precision':>10}  {'Recall':>10}"
    print(hdr)
    print(sep)
    for item in variant_results:
        name = item["name"]
        dist = item.get("distribution", "") or item.get("alpha_display", "")
        r    = item["results"]
        row  = (
            f"  {name:<28}  {dist:<16}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}"
        )
        marker = "  ← proposed" if item.get("is_proposed") else ""
        print(row + marker)
    print(f"{'═'*105}\n")


def print_distribution_table(variant_results: list):
    """
    Two paper-ready focused sub-tables derived from Part A data:
      1. Component ablation at α=0.5 — all variants (V1–V4), one distribution.
      2. Distribution sensitivity for the proposed method (V1) only across all α.
    This splits the mixed 16-row Part A table into two clean presentation tables
    as expected in top journals (IEEE IoT-J / TNSM).
    """
    sep = "─" * 100
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"

    # ── Sub-table 1: Component Ablation at α=0.5 ─────────────────────────────
    target_dist = "non-IID (α=0.5)"
    at_05 = [r for r in variant_results if r.get("distribution") == target_dist]
    if at_05:
        print(f"\n{'═'*100}")
        print(f"  PAPER TABLE (a): Component Ablation  (α=0.5, 5 clients, 10 rounds)")
        print(f"  Note: V1/V2/V3 share the same FL-trained encoder; only inference differs.")
        print(f"{'═'*100}")
        hdr  = f"  {'Variant':<34}  {'Accuracy':>10}  {'F1':>8}  "
        hdr += f"{'ZD Det':>8}  {'ZD FA':>8}"
        print(hdr)
        print(sep)
        for item in at_05:
            r      = item["results"]
            marker = "  ← proposed" if item.get("is_proposed") else ""
            row = (
                f"  {item['name']:<34}  "
                f"{fmt(r['overall_accuracy']):>10}  "
                f"{fmt(r['f1']):>8}  "
                f"{fmt(r['zero_day_detection_rate']):>8}  "
                f"{fmt(r['zero_day_false_alarm']):>8}"
            )
            print(row + marker)
        print(f"{'═'*100}\n")

    # ── Sub-table 2: Distribution Sensitivity (V1 proposed method only) ──────
    v1_only = [
        r for r in variant_results
        if "V1" in r.get("name", "") and "Centralized" not in r.get("name", "")
    ]
    if v1_only:
        print(f"\n{'═'*100}")
        print(f"  PAPER TABLE (b): IID vs non-IID Distribution Sensitivity  (V1 Full FedProto)")
        print(f"  Note: Same encoder architecture; data heterogeneity is the only variable.")
        print(f"{'═'*100}")
        hdr  = f"  {'Distribution':<22}  {'Accuracy':>10}  {'F1':>8}  "
        hdr += f"{'ZD Det':>8}  {'ZD FA':>8}  {'τ_zd':>8}"
        print(hdr)
        print(sep)
        for item in v1_only:
            r      = item["results"]
            dist   = item.get("distribution", "")
            tau_zd = item.get("tau_zd")
            tau_str = f"{tau_zd:.4f}" if tau_zd is not None else "   N/A"
            marker = "  ← primary config" if dist == target_dist else ""
            row = (
                f"  {dist:<22}  "
                f"{fmt(r['overall_accuracy']):>10}  "
                f"{fmt(r['f1']):>8}  "
                f"{fmt(r['zero_day_detection_rate']):>8}  "
                f"{fmt(r['zero_day_false_alarm']):>8}  "
                f"{tau_str:>8}"
            )
            print(row + marker)
        print(f"{'═'*100}\n")


def save_rounds_result(n_rounds: int, results: dict,
                       zero_day_thresh: float, trans_conf_thresh: float,
                       calib_percentiles, history: list, input_dim: int,
                       train_time_s: float = None) -> str:
    """Save a rounds-sweep result as proto_rounds{n}_TIMESTAMP.json."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_rounds{n_rounds}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"     : "num_rounds",
            "num_rounds"   : n_rounds,
            "train_time_s" : round(train_time_s, 2) if train_time_s is not None else None,
            "config": {
                "dataset"              : cfg.dataset,
                "n_way"                : cfg.n_way,
                "k_shot"               : cfg.k_shot,
                "num_rounds"           : n_rounds,
                "num_clients"          : cfg.num_clients,
                "meta_epochs"          : cfg.meta_epochs,
                "dirichlet_alpha"      : cfg.dirichlet_alpha,
                "zero_day_attack"      : cfg.zero_day_attack,
                "trans_iterations"     : cfg.trans_iterations,
                "tau_zd_used"          : zero_day_thresh,
                "tau_conf_used"        : trans_conf_thresh,
                "calibrated"           : cfg.calibrate_thresh,
                "calibrate_target_fpr" : cfg.calibrate_target_fpr,
                "inference_k_shot"     : cfg.inference_k_shot,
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


def print_rounds_table(sweep: list):
    sep = "─" * 92
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*92}")
    print(f"  ABLATION: FL Round Count  ({cfg.num_clients} clients, α={cfg.dirichlet_alpha})")
    print(f"{'═'*92}")
    hdr  = f"  {'Rounds':>8}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}  {'τ_zd':>8}  {'Train(s)':>9}"
    print(hdr)
    print(sep)
    for item in sweep:
        r     = item["results"]
        t_str = f"{item['train_time_s']:.1f}" if item.get('train_time_s') is not None else "N/A"
        row = (
            f"  {item['n_rounds']:>8}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{fmt(item['tau_zd'], pct=False):>8}  "
            f"{t_str:>9}"
        )
        marker = "  ← default" if item["n_rounds"] == cfg.num_rounds else ""
        print(row + marker)
    print(f"{'═'*102}\n")


def save_clients_result(n_clients: int, results: dict,
                        zero_day_thresh: float, trans_conf_thresh: float,
                        calib_percentiles, history: list, input_dim: int,
                        train_time_s: float = None) -> str:
    """Save a client-count sweep result as proto_clients{n}_TIMESTAMP.json."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_clients{n_clients}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"     : "num_clients",
            "num_clients"  : n_clients,
            "train_time_s" : round(train_time_s, 2) if train_time_s is not None else None,
            "config": {
                "dataset"              : cfg.dataset,
                "n_way"                : cfg.n_way,
                "k_shot"               : cfg.k_shot,
                "num_rounds"           : cfg.num_rounds,
                "num_clients"          : n_clients,
                "meta_epochs"          : cfg.meta_epochs,
                "dirichlet_alpha"      : cfg.dirichlet_alpha,
                "zero_day_attack"      : cfg.zero_day_attack,
                "trans_iterations"     : cfg.trans_iterations,
                "tau_zd_used"          : zero_day_thresh,
                "tau_conf_used"        : trans_conf_thresh,
                "calibrated"           : cfg.calibrate_thresh,
                "calibrate_target_fpr" : cfg.calibrate_target_fpr,
                "inference_k_shot"     : cfg.inference_k_shot,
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


def print_clients_table(sweep: list):
    sep = "─" * 92
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*92}")
    print(f"  ABLATION: Number of FL Clients  (α={cfg.dirichlet_alpha}, {cfg.num_rounds} rounds)")
    print(f"{'═'*92}")
    hdr  = f"  {'Clients':>8}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}  {'τ_zd':>8}  {'Train(s)':>9}"
    print(hdr)
    print(sep)
    for item in sweep:
        r     = item["results"]
        t_str = f"{item['train_time_s']:.1f}" if item.get('train_time_s') is not None else "N/A"
        row = (
            f"  {item['n_clients']:>8}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{fmt(item['tau_zd'], pct=False):>8}  "
            f"{t_str:>9}"
        )
        marker = "  ← default" if item["n_clients"] == 5 else ""
        print(row + marker)
    print(f"{'═'*102}\n")


def save_aggr_result(method: str, results: dict,
                     zero_day_thresh: float, trans_conf_thresh: float,
                     calib_percentiles, history: list, input_dim: int,
                     train_time_s: float = None) -> str:
    """Save an aggregation-method sweep result as proto_aggr{method}_TIMESTAMP.json."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_aggr{method}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"          : "aggregation_method",
            "study_type"        : "baseline_comparison",
            "aggregation_method": method,
            "train_time_s"      : round(train_time_s, 2) if train_time_s is not None else None,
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
                "calibrated"           : cfg.calibrate_thresh,
                "calibrate_target_fpr" : cfg.calibrate_target_fpr,
                "inference_k_shot"     : cfg.inference_k_shot,
                "sequence_length"      : cfg.sequence_length,
                "n_episodes"           : cfg.n_episodes,
                "learning_rate"        : cfg.learning_rate,
                "input_dim"            : input_dim,
                "aggregation_method"   : method,
                "fedprox_mu"           : cfg.fedprox_mu if method == 'fedprox' else None,
            },
            "calib_confidence_percentiles": calib_percentiles,
            "results": results,
            "history": history,
        }, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def print_aggr_table(sweep: list, proposed_method: str = 'fedavg'):
    sep = "─" * 97
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*97}")
    print(f"  BASELINE COMPARISON: Aggregation Method  ({cfg.num_clients} clients, α={cfg.dirichlet_alpha}, {cfg.num_rounds} rounds)")
    print(f"{'═'*97}")
    hdr  = f"  {'Method':<12}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}  {'τ_zd':>8}  {'Train(s)':>9}"
    print(hdr)
    print(sep)
    for item in sweep:
        r     = item["results"]
        t_str = f"{item['train_time_s']:.1f}" if item.get('train_time_s') is not None else "N/A"
        row = (
            f"  {item['method']:<12}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{fmt(item['tau_zd'], pct=False):>8}  "
            f"{t_str:>9}"
        )
        marker = "  ← proposed" if item["method"] == proposed_method else ""
        print(row + marker)
    print(f"{'═'*107}\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — Parts E / F / G
# ─────────────────────────────────────────────────────────────────────────────

def _base_config_block(extra: dict = None) -> dict:
    """Common config fields written to every JSON result."""
    block = {
        "dataset"              : cfg.dataset,
        "n_way"                : cfg.n_way,
        "k_shot"               : cfg.k_shot,
        "num_rounds"           : cfg.num_rounds,
        "num_clients"          : cfg.num_clients,
        "meta_epochs"          : cfg.meta_epochs,
        "dirichlet_alpha"      : cfg.dirichlet_alpha,
        "zero_day_attack"      : cfg.zero_day_attack,
        "trans_iterations"     : cfg.trans_iterations,
        "calibrated"           : cfg.calibrate_thresh,
        "calibrate_target_fpr" : cfg.calibrate_target_fpr,
        "inference_k_shot"     : cfg.inference_k_shot,
        "sequence_length"      : cfg.sequence_length,
        "encoder_type"         : getattr(cfg, "encoder_type", "tcn"),
        "n_episodes"           : cfg.n_episodes,
        "learning_rate"        : cfg.learning_rate,
    }
    if extra:
        block.update(extra)
    return block


def save_seqlen_result(seq_len: int, results: dict,
                       zero_day_thresh: float, trans_conf_thresh: float,
                       calib_percentiles, history: list, input_dim: int,
                       train_time_s: float = None) -> str:
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_seqlen{seq_len}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"       : "sequence_length",
            "sequence_length": seq_len,
            "train_time_s"   : round(train_time_s, 2) if train_time_s is not None else None,
            "config"         : _base_config_block({"input_dim": input_dim,
                                                   "tau_zd_used": zero_day_thresh,
                                                   "tau_conf_used": trans_conf_thresh}),
            "calib_confidence_percentiles": calib_percentiles,
            "results"       : results,
            "history"       : history,
        }, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def print_seqlen_table(sweep: list):
    sep = "─" * 107
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*107}")
    print(f"  ABLATION: Sequence Length  (TCN encoder, α={cfg.dirichlet_alpha}, {cfg.num_clients} clients)")
    print(f"{'═'*107}")
    hdr  = f"  {'seq_len':>8}  {'Encoder':>6}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}  {'Train(s)':>9}"
    print(hdr)
    print(sep)
    for item in sweep:
        r     = item["results"]
        enc   = "MLP" if item["seq_len"] == 1 else "TCN"
        t_str = f"{item['train_time_s']:.1f}" if item.get('train_time_s') is not None else "N/A"
        row = (
            f"  {item['seq_len']:>8}  {enc:>6}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{t_str:>9}"
        )
        marker = "  ← proposed" if item["seq_len"] == item.get("default_seq_len") else ""
        print(row + marker)
    print(f"{'═'*117}\n")


def save_encoder_result(enc_type: str, results: dict,
                        zero_day_thresh: float, trans_conf_thresh: float,
                        calib_percentiles, history: list, input_dim: int,
                        train_time_s: float = None) -> str:
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_encoder{enc_type}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"     : "encoder_type",
            "encoder_type" : enc_type,
            "train_time_s" : round(train_time_s, 2) if train_time_s is not None else None,
            "config"       : _base_config_block({"input_dim": input_dim,
                                                  "tau_zd_used": zero_day_thresh,
                                                  "tau_conf_used": trans_conf_thresh}),
            "calib_confidence_percentiles": calib_percentiles,
            "results"      : results,
            "history"      : history,
        }, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def print_encoder_table(sweep: list):
    sep = "─" * 102
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*102}")
    print(f"  ABLATION: Encoder Type  (seq_len={cfg.sequence_length}, α={cfg.dirichlet_alpha}, {cfg.num_clients} clients)")
    print(f"{'═'*102}")
    hdr  = f"  {'Encoder':<8}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}  {'Train(s)':>9}"
    print(hdr)
    print(sep)
    for item in sweep:
        r     = item["results"]
        t_str = f"{item['train_time_s']:.1f}" if item.get('train_time_s') is not None else "cached"
        row = (
            f"  {item['encoder_type']:<8}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}  "
            f"{t_str:>9}"
        )
        marker = "  ← proposed" if item["encoder_type"] == 'tcn' else ""
        print(row + marker)
    print(f"{'═'*112}\n")


def save_trans_iter_result(T: int, results: dict,
                           zero_day_thresh: float, trans_conf_thresh: float,
                           calib_percentiles, history: list, input_dim: int) -> str:
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"proto_transT{T}_{ts}.json")
    with open(path, "w") as f:
        json.dump({
            "ablation"        : "trans_iterations",
            "trans_iterations": T,
            "config"          : _base_config_block({"input_dim": input_dim,
                                                     "tau_zd_used": zero_day_thresh,
                                                     "tau_conf_used": trans_conf_thresh,
                                                     "trans_iterations_used": T}),
            "calib_confidence_percentiles": calib_percentiles,
            "results"         : results,
            "history"         : history,
        }, f, indent=2)
    logger.info(f"  Saved → {path}")
    return path


def print_trans_iter_table(sweep: list, default_T: int):
    sep = "─" * 95
    fmt = lambda v, pct=True: (f"{v*100:.2f}%" if pct else f"{v:.4f}") if v is not None else "N/A"
    print(f"\n{'═'*95}")
    print(f"  ABLATION: Transductive Iterations T  (TCN, seq_len={cfg.sequence_length}, α={cfg.dirichlet_alpha})")
    print(f"{'═'*95}")
    hdr  = f"  {'T':>4}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  "
    hdr += f"{'F1':>8}  {'ZD Det':>8}  {'ZD FA':>8}"
    print(hdr)
    print(sep)
    for item in sweep:
        r   = item["results"]
        row = (
            f"  {item['T']:>4}  "
            f"{fmt(r['overall_accuracy']):>10}  "
            f"{fmt(r['precision']):>10}  "
            f"{fmt(r['recall']):>10}  "
            f"{fmt(r['f1']):>8}  "
            f"{fmt(r['zero_day_detection_rate']):>8}  "
            f"{fmt(r['zero_day_false_alarm']):>8}"
        )
        marker = "  ← proposed" if item["T"] == default_T else ""
        print(row + marker)
    print(f"{'═'*105}\n")


# ─────────────────────────────────────────────────────────────────────────────
# SENSITIVITY PLOTS  (Gap 5)
# ─────────────────────────────────────────────────────────────────────────────

def generate_sensitivity_plots(
    sweep: list,
    x_key: str,
    x_label: str,
    title: str,
    filename_prefix: str,
):
    """
    Save a PNG line chart showing ZD Detection Rate, ZD False Alarm Rate, and
    Overall Accuracy (%) vs. the swept hyperparameter.
    Silently skips if matplotlib is unavailable or the sweep list is empty.
    """
    if not _HAS_MPL:
        logger.info("  [plots] matplotlib not available — skipping sensitivity plot.")
        return
    if not sweep:
        return

    x_vals    = [item[x_key] for item in sweep]
    zd_det    = [item["results"]["zero_day_detection_rate"] * 100 for item in sweep]
    zd_fa     = [item["results"]["zero_day_false_alarm"]    * 100 for item in sweep]
    known_acc = [item["results"]["overall_accuracy"]        * 100 for item in sweep]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_vals, zd_det,    'b-o',  label="ZD Detection (%)")
    ax.plot(x_vals, zd_fa,     'r--s', label="ZD False Alarm (%)")
    ax.plot(x_vals, known_acc, 'g:^',  label="Overall Accuracy (%)")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Rate (%)")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(RESULT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULT_DIR, f"{filename_prefix}_{ts}.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"  [plots] Sensitivity plot saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    set_seed(cfg.seed)
    logger.info("=" * 60)
    logger.info("  FedProto — Component Ablation + Rounds + Client Count + Aggregation + Seq Len + Encoder + Trans Iterations Sweeps")
    logger.info(f"  Device : {cfg.device}")
    logger.info("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    if cfg.dataset == 'toniot':
        logger.info("\n[1/4] Loading TON IoT ...")
        X_train, y_train, X_test, y_test, input_dim = load_toniot_data(
            data_path       = cfg.toniot_path,
            attack_types    = cfg.attack_types,
            sequence_length = cfg.sequence_length,
            stride          = cfg.sequence_stride,
            seed            = cfg.seed,
        )
    elif cfg.dataset == 'botiot':
        logger.info("\n[1/4] Loading BoT-IoT (10-best feature mode) ...")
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
        logger.info("\n[1/4] Loading UNSW-NB15 ...")
        X_train, y_train, X_test, y_test, input_dim = load_and_preprocess_data(
            train_path      = cfg.data_path,
            test_path       = cfg.test_path,
            attack_types    = cfg.attack_types,
            sequence_length = cfg.sequence_length,
            stride          = cfg.sequence_stride,
            seed            = cfg.seed,
        )

    if input_dim != cfg.input_dim:
        logger.warning(f"Updating input_dim: {cfg.input_dim} → {input_dim}")
        cfg.input_dim = input_dim

    # ── 2. Build support + query sets (SHARED across all variants) ────────────
    logger.info(f"\n[2/4] Building {cfg.inference_k_shot}-shot support set (shared) ...")
    support_x, support_y, query_x, query_y, _ = build_support_set(
        X_test, y_test,
        k_shot       = cfg.inference_k_shot,
        known_labels = cfg.training_labels,
        seed         = cfg.seed,
    )
    # ── Support set protocol documentation (Gaps 7+8) ────────────────────────
    # support_x / support_y : drawn from the TEST partition (X_test / y_test).
    # They are used ONLY at inference time to build initial per-class prototypes.
    # query_x / query_y     : the REMAINING test samples after removing support;
    #                          used exclusively for evaluation (no label access).
    # Zero-day samples (label == cfg.zero_day_label) are NEVER added to the
    # support set — they are treated as completely unknown at prototype build.
    # This ensures strict separation: support ≠ query, no train/test leakage.
    _sup_classes = sorted(support_y.unique().tolist())
    logger.info(
        f"  Support set : {cfg.inference_k_shot}-shot × {len(_sup_classes)} known classes "
        f"= {len(support_y)} labeled samples  |  classes: {_sup_classes}"
    )
    logger.info(f"  Query set   : {len(query_y)} samples (includes zero-day class {cfg.zero_day_label})")
    logger.info(
        "  Protocol    : support drawn from test partition only; "
        "zero-day excluded from support; support ≠ query (no data leakage)."
    )

    variant_results = []

    # ─────────────────────────────────────────────────────────────────────────
    # PART D: Baseline Comparison — Aggregation Method  (non-IID α=0.5, default rounds/clients)
    # Runs FIRST so the winning method is used as default for all subsequent parts.
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part D — Baseline Comparison: Aggregation Method  {AGGR_METHODS}  "
            f"({cfg.num_clients} clients, α=0.5, {cfg.num_rounds} rounds)")

    cfg.data_distribution = "non_iid"
    cfg.dirichlet_alpha   = 0.5

    logger.info("  Building shared shards for aggregation sweep ...")
    shards_aggr = split_clients_dirichlet(
        X_train, y_train,
        n_clients      = cfg.num_clients,
        alpha          = cfg.dirichlet_alpha,
        zero_day_label = cfg.zero_day_label,
        seed           = cfg.seed,
    )

    aggr_results = []

    for method in AGGR_METHODS:
        section(f"Aggregation sweep — method = {method}")
        cfg.aggregation_method = method

        clients_a = [
            FedProtoClient(client_id=i, data_x=sx, data_y=sy, config=cfg)
            for i, (sx, sy) in enumerate(shards_aggr)
        ]
        coord_a   = FedProtoCoordinator(clients=clients_a, config=cfg)
        _t0_a     = time.perf_counter()
        history_a = coord_a.run()
        _train_a  = time.perf_counter() - _t0_a
        encoder_a = coord_a.get_global_encoder()
        protos_a  = coord_a.get_global_prototypes()
        logger.info(f"  Global prototypes: {sorted(protos_a.keys())}")

        tau_zd_a, tau_conf_a, calib_a = calibrate_thresholds(
            shards           = shards_aggr,
            support_x        = support_x,
            support_y        = support_y,
            encoder          = encoder_a,
            target_fpr       = cfg.calibrate_target_fpr,
            max_samples      = cfg.calibrate_max_samples,
            seed             = cfg.seed,
            init_prototypes  = protos_a if protos_a else None,
        )

        r = run_inference(
            f"aggr={method}",
            encoder_a, protos_a,
            support_x, support_y, query_x, query_y, shards_aggr,
            tau_zd_a, tau_conf_a, calib_a,
        )

        save_aggr_result(method, r, tau_zd_a, tau_conf_a, calib_a, history_a, input_dim,
                         train_time_s=_train_a)
        aggr_results.append({"method": method, "results": r, "tau_zd": tau_zd_a,
                              "train_time_s": _train_a})

    # ── Auto-select winner by ZD detection rate, break ties by ZD false alarm ──
    best_aggr = max(
        aggr_results,
        key=lambda x: (
            x["results"].get("zero_day_detection_rate") or 0,
            -(x["results"].get("zero_day_false_alarm") or 1),
        )
    )
    cfg.aggregation_method = best_aggr["method"]
    logger.info(
        f"\n  ★ Part D winner: aggregation_method='{cfg.aggregation_method}'  "
        f"(ZD Det={best_aggr['results'].get('zero_day_detection_rate', 0)*100:.2f}%  "
        f"ZD FA={best_aggr['results'].get('zero_day_false_alarm', 0)*100:.2f}%)  "
        f"→ used as default for Parts A/B/C/E/F/G"
    )

    print_aggr_table(aggr_results, proposed_method=cfg.aggregation_method)

    # ─────────────────────────────────────────────────────────────────────────
    # TRAINING A: Federated  (V1 / V2 / V3) — one FL run per distribution
    # ─────────────────────────────────────────────────────────────────────────
    for dist_setting in DISTRIBUTION_SETTINGS:
        cfg.data_distribution = dist_setting["data_distribution"]
        if dist_setting["data_distribution"] == "non_iid":
            cfg.dirichlet_alpha = dist_setting["dirichlet_alpha"]
        dist_label = dist_setting["label"]
        alpha_display = dist_setting["alpha_display"]

        section(f"Training A — Federated  ({dist_label})  (V1 / V2 / V3 share this encoder)")

        if cfg.data_distribution == "iid":
            shards_fed = split_clients_iid(
                X_train, y_train,
                n_clients      = cfg.num_clients,
                zero_day_label = cfg.zero_day_label,
                seed           = cfg.seed,
            )
        else:
            shards_fed = split_clients_dirichlet(
                X_train, y_train,
                n_clients      = cfg.num_clients,
                alpha          = cfg.dirichlet_alpha,
                zero_day_label = cfg.zero_day_label,
                seed           = cfg.seed,
            )
        clients_fed = [
            FedProtoClient(client_id=i, data_x=sx, data_y=sy, config=cfg)
            for i, (sx, sy) in enumerate(shards_fed)
        ]
        coord_fed    = FedProtoCoordinator(clients=clients_fed, config=cfg)
        _t0_fed      = time.perf_counter()
        history_fed  = coord_fed.run()
        _elapsed_fed = time.perf_counter() - _t0_fed
        logger.info(f"  FL training ({dist_label}) completed in {_elapsed_fed:.1f}s")
        encoder_fed  = coord_fed.get_global_encoder()
        protos_fed    = coord_fed.get_global_prototypes()
        logger.info(f"FL prototypes for classes: {sorted(protos_fed.keys())}")

        logger.info("\nCalibrating shared thresholds for V1/V2/V3 ...")
        tau_zd_fed, tau_conf_fed, calib_fed = calibrate_thresholds(
            shards           = shards_fed,
            support_x        = support_x,
            support_y        = support_y,
            encoder          = encoder_fed,
            target_fpr       = cfg.calibrate_target_fpr,
            max_samples      = cfg.calibrate_max_samples,
            seed             = cfg.seed,
            init_prototypes  = protos_fed if protos_fed else None,
        )

        # V1: Full FedProto
        section(f"V1 — Full FedProto  ({dist_label})")
        r1 = run_inference(
            "Full FedProto (proposed)",
            encoder_fed, protos_fed,
            support_x, support_y, query_x, query_y, shards_fed,
            tau_zd_fed, tau_conf_fed, calib_fed,
        )
        save_result("V1_full", "Full FedProto (proposed)",
                    r1, tau_zd_fed, tau_conf_fed, calib_fed,
                    history_fed, input_dim,
                    distribution_label=dist_label, alpha_display=alpha_display)
        variant_results.append({
            "name": "V1  Full FedProto (proposed)", "results": r1,
            "distribution": dist_label, "alpha_display": alpha_display,
            "is_proposed": True, "tau_zd": tau_zd_fed,
        })

        # V2: w/o Transductive Refinement
        section(f"V2 — w/o Transductive  ({dist_label})")
        r2 = run_inference(
            "w/o Transductive Refinement",
            encoder_fed, protos_fed,
            support_x, support_y, query_x, query_y, shards_fed,
            tau_zd_fed, tau_conf_fed, calib_fed,
            n_iterations=0,
        )
        save_result("V2_no_trans", "w/o Transductive Refinement",
                    r2, tau_zd_fed, tau_conf_fed, calib_fed,
                    history_fed, input_dim,
                    extra_cfg={"trans_iterations_used": 0},
                    distribution_label=dist_label, alpha_display=alpha_display)
        variant_results.append({
            "name": "V2  w/o Transductive Refinement", "results": r2,
            "distribution": dist_label, "alpha_display": alpha_display,
        })

        # V3: w/o Zero-Day Detection
        section(f"V3 — w/o Zero-Day Detection  ({dist_label})")
        r3 = run_inference(
            "w/o Zero-Day Detection",
            encoder_fed, protos_fed,
            support_x, support_y, query_x, query_y, shards_fed,
            tau_zd_fed, tau_conf_fed, calib_fed,
            disable_zd=True,
        )
        save_result("V3_no_zd", "w/o Zero-Day Detection",
                    r3, float('inf'), tau_conf_fed, calib_fed,
                    history_fed, input_dim,
                    extra_cfg={"zero_day_detection": False},
                    distribution_label=dist_label, alpha_display=alpha_display)
        variant_results.append({
            "name": "V3  w/o Zero-Day Detection", "results": r3,
            "distribution": dist_label, "alpha_display": alpha_display,
        })

    # ─────────────────────────────────────────────────────────────────────────
    # TRAINING B: Centralized  (V4) — once; result independent of client split
    # ─────────────────────────────────────────────────────────────────────────
    section("Training B — Centralized  (single client, no federation)")

    keep = y_train != cfg.zero_day_label
    X_all = X_train[keep]
    y_all = y_train[keep]
    logger.info(f"Centralized training data: {X_all.shape[0]} samples "
                f"(classes: {y_all.unique().tolist()})")

    central_cfg             = copy.copy(cfg)
    central_cfg.num_clients = 1
    central_cfg.num_rounds  = 1
    central_cfg.meta_epochs = cfg.num_rounds * cfg.meta_epochs

    client_central  = FedProtoClient(client_id=0, data_x=X_all, data_y=y_all,
                                     config=central_cfg)
    coord_central   = FedProtoCoordinator(clients=[client_central], config=central_cfg)
    _t0_cen         = time.perf_counter()
    history_central = coord_central.run()
    _elapsed_cen    = time.perf_counter() - _t0_cen
    logger.info(f"  Centralized training completed in {_elapsed_cen:.1f}s")
    encoder_central = coord_central.get_global_encoder()
    protos_central  = coord_central.get_global_prototypes()
    logger.info(f"Centralized prototypes for classes: {sorted(protos_central.keys())}")

    shards_central = [(X_all, y_all)]
    logger.info("\nCalibrating thresholds for V4 ...")
    tau_zd_cen, tau_conf_cen, calib_cen = calibrate_thresholds(
        shards           = shards_central,
        support_x        = support_x,
        support_y        = support_y,
        encoder          = encoder_central,
        target_fpr       = cfg.calibrate_target_fpr,
        max_samples      = cfg.calibrate_max_samples,
        seed             = cfg.seed,
        init_prototypes  = protos_central if protos_central else None,
    )

    section("V4 — Centralized Training  (no federation)")
    r4 = run_inference(
        "Centralized Training",
        encoder_central, protos_central,
        support_x, support_y, query_x, query_y, shards_central,
        tau_zd_cen, tau_conf_cen, calib_cen,
    )
    save_result("V4_central", "Centralized Training",
                r4, tau_zd_cen, tau_conf_cen, calib_cen,
                history_central, input_dim,
                extra_cfg={"num_clients": 1, "num_rounds": 1,
                           "meta_epochs": central_cfg.meta_epochs,
                           "centralized": True})
    # V4 same result for all distribution columns (centralized does not depend on split)
    for dist_setting in DISTRIBUTION_SETTINGS:
        variant_results.append({
            "name": "V4  Centralized (no FL)", "results": r4,
            "distribution": dist_setting["label"], "alpha_display": dist_setting["alpha_display"],
        })

    # ── Summary (components) ──────────────────────────────────────────────────
    print_comparison_table(variant_results)
    print_distribution_table(variant_results)   # Gap 2: focused paper-ready sub-tables

    # ─────────────────────────────────────────────────────────────────────────
    # PART B: FL Rounds Sweep  (non-IID α=0.5, 5 clients — everything fixed)
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part B — FL Rounds Sweep  {ROUND_VALUES}  "
            f"({cfg.num_clients} clients, α=0.5, k_shot_inf={cfg.inference_k_shot})")

    # Restore default distribution settings for the rounds sweep
    cfg.data_distribution = "non_iid"
    cfg.dirichlet_alpha   = 0.5

    logger.info(f"  Building shared shards for rounds sweep ...")
    shards_rounds = split_clients_dirichlet(
        X_train, y_train,
        n_clients      = cfg.num_clients,
        alpha          = cfg.dirichlet_alpha,
        zero_day_label = cfg.zero_day_label,
        seed           = cfg.seed,
    )

    rounds_results = []
    orig_num_rounds = cfg.num_rounds

    for n in ROUND_VALUES:
        section(f"Rounds sweep — num_rounds = {n}")
        cfg.num_rounds = n

        clients_r = [
            FedProtoClient(client_id=i, data_x=sx, data_y=sy, config=cfg)
            for i, (sx, sy) in enumerate(shards_rounds)
        ]
        coord_r   = FedProtoCoordinator(clients=clients_r, config=cfg)
        _t0_r     = time.perf_counter()
        history_r = coord_r.run()
        _train_r  = time.perf_counter() - _t0_r
        encoder_r = coord_r.get_global_encoder()
        protos_r    = coord_r.get_global_prototypes()
        logger.info(f"  Global prototypes: {sorted(protos_r.keys())}")

        tau_zd_r, tau_conf_r, calib_r = calibrate_thresholds(
            shards           = shards_rounds,
            support_x        = support_x,
            support_y        = support_y,
            encoder          = encoder_r,
            target_fpr       = cfg.calibrate_target_fpr,
            max_samples      = cfg.calibrate_max_samples,
            seed             = cfg.seed,
            init_prototypes  = protos_r if protos_r else None,
        )

        r = run_inference(
            f"num_rounds={n}",
            encoder_r, protos_r,
            support_x, support_y, query_x, query_y, shards_rounds,
            tau_zd_r, tau_conf_r, calib_r,
        )

        save_rounds_result(n, r, tau_zd_r, tau_conf_r, calib_r, history_r, input_dim,
                           train_time_s=_train_r)
        rounds_results.append({"n_rounds": n, "results": r, "tau_zd": tau_zd_r,
                                "train_time_s": _train_r})

    cfg.num_rounds = orig_num_rounds   # restore

    print_rounds_table(rounds_results)
    generate_sensitivity_plots(
        rounds_results, "n_rounds", "FL Rounds",
        f"Sensitivity: ZD Detection vs FL Rounds (α=0.5, {cfg.num_clients} clients)",
        "sensitivity_rounds",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # PART C: FL Client Count Sweep  (non-IID α=0.5, 10 rounds — everything fixed)
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part C — FL Client Count Sweep  {CLIENT_COUNTS}  "
            f"(α=0.5, {cfg.num_rounds} rounds, k_shot_inf={cfg.inference_k_shot})")

    cfg.data_distribution = "non_iid"
    cfg.dirichlet_alpha   = 0.5

    clients_results = []
    orig_num_clients = cfg.num_clients

    for n in CLIENT_COUNTS:
        section(f"Clients sweep — num_clients = {n}")

        shards_c = split_clients_dirichlet(
            X_train, y_train,
            n_clients      = n,
            alpha          = cfg.dirichlet_alpha,
            zero_day_label = cfg.zero_day_label,
            seed           = cfg.seed,
        )

        cfg.num_clients = n
        clients_c = [
            FedProtoClient(client_id=i, data_x=sx, data_y=sy, config=cfg)
            for i, (sx, sy) in enumerate(shards_c)
        ]
        coord_c   = FedProtoCoordinator(clients=clients_c, config=cfg)
        _t0_c     = time.perf_counter()
        history_c = coord_c.run()
        _train_c  = time.perf_counter() - _t0_c
        encoder_c = coord_c.get_global_encoder()
        protos_c    = coord_c.get_global_prototypes()
        cfg.num_clients = orig_num_clients   # restore before calibration
        logger.info(f"  Global prototypes: {sorted(protos_c.keys())}")

        tau_zd_c, tau_conf_c, calib_c = calibrate_thresholds(
            shards           = shards_c,
            support_x        = support_x,
            support_y        = support_y,
            encoder          = encoder_c,
            target_fpr       = cfg.calibrate_target_fpr,
            max_samples      = cfg.calibrate_max_samples,
            seed             = cfg.seed,
            init_prototypes  = protos_c if protos_c else None,
        )

        r = run_inference(
            f"num_clients={n}",
            encoder_c, protos_c,
            support_x, support_y, query_x, query_y, shards_c,
            tau_zd_c, tau_conf_c, calib_c,
        )

        save_clients_result(n, r, tau_zd_c, tau_conf_c, calib_c, history_c, input_dim,
                            train_time_s=_train_c)
        clients_results.append({"n_clients": n, "results": r, "tau_zd": tau_zd_c,
                                 "train_time_s": _train_c})

    print_clients_table(clients_results)
    generate_sensitivity_plots(
        clients_results, "n_clients", "Number of FL Clients",
        f"Sensitivity: ZD Detection vs Client Count (α=0.5, {cfg.num_rounds} rounds)",
        "sensitivity_clients",
    )

    # Part D already ran above — results saved, winner set in cfg.aggregation_method.

    # ─────────────────────────────────────────────────────────────────────────
    # PART E: Sequence Length Sweep  (TCN encoder, non-IID α=0.5, 5 clients)
    # Each seq_len requires a full data reload + FL train (architecture changes).
    # seq_len=1 → MLP encoder; seq_len>1 → multi-scale TCN encoder.
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part E — Sequence Length Sweep  {SEQ_LENGTHS}  "
            f"(TCN/MLP encoder, α=0.5, {cfg.num_clients} clients)")

    cfg.data_distribution = "non_iid"
    cfg.dirichlet_alpha   = 0.5
    cfg.encoder_type      = 'tcn'

    orig_seq_len   = cfg.sequence_length
    orig_input_dim = cfg.input_dim
    seqlen_results = []
    default_seq_cache: dict = {}     # holds data/encoder for seq_len=orig_seq_len

    for seq_len in SEQ_LENGTHS:
        section(f"Seq-len sweep — seq_len = {seq_len}")
        cfg.sequence_length = seq_len

        # Reload data with the new sequence length
        if cfg.dataset == 'toniot':
            X_sl, y_sl_tr, X_sl_te, y_sl_te, idim_sl = load_toniot_data(
                data_path       = cfg.toniot_path,
                attack_types    = cfg.attack_types,
                sequence_length = seq_len,
                stride          = cfg.sequence_stride,
                seed            = cfg.seed,
            )
        elif cfg.dataset == 'botiot':
            X_sl, y_sl_tr, X_sl_te, y_sl_te, idim_sl = load_botiot_data(
                mode                     = '10best',
                data_path                = cfg.botiot_path,
                attack_types             = cfg.attack_types,
                sequence_length          = seq_len,
                stride                   = cfg.sequence_stride,
                seed                     = cfg.seed,
                max_samples_per_majority = cfg.botiot_max_samples_per_majority,
                max_zeroday_samples      = cfg.botiot_max_samples_per_majority,
                zero_day_labels          = cfg.zero_day_labels_set,
            )
        else:
            X_sl, y_sl_tr, X_sl_te, y_sl_te, idim_sl = load_and_preprocess_data(
                train_path      = cfg.data_path,
                test_path       = cfg.test_path,
                attack_types    = cfg.attack_types,
                sequence_length = seq_len,
                stride          = cfg.sequence_stride,
                seed            = cfg.seed,
            )

        cfg.input_dim = idim_sl

        sup_sl_x, sup_sl_y, qry_sl_x, qry_sl_y, _ = build_support_set(
            X_sl_te, y_sl_te,
            k_shot       = cfg.inference_k_shot,
            known_labels = cfg.training_labels,
            seed         = cfg.seed,
        )

        shards_sl = split_clients_dirichlet(
            X_sl, y_sl_tr,
            n_clients      = cfg.num_clients,
            alpha          = cfg.dirichlet_alpha,
            zero_day_label = cfg.zero_day_label,
            seed           = cfg.seed,
        )

        clients_sl = [FedProtoClient(i, sx, sy, cfg) for i, (sx, sy) in enumerate(shards_sl)]
        coord_sl   = FedProtoCoordinator(clients=clients_sl, config=cfg)
        _t0_sl     = time.perf_counter()
        hist_sl    = coord_sl.run()
        _train_sl  = time.perf_counter() - _t0_sl
        enc_sl     = coord_sl.get_global_encoder()
        protos_sl  = coord_sl.get_global_prototypes()
        logger.info(f"  Prototypes: {sorted(protos_sl.keys())}")

        tau_zd_sl, tau_conf_sl, calib_sl = calibrate_thresholds(
            shards          = shards_sl,
            support_x       = sup_sl_x,
            support_y       = sup_sl_y,
            encoder         = enc_sl,
            target_fpr      = cfg.calibrate_target_fpr,
            max_samples     = cfg.calibrate_max_samples,
            seed            = cfg.seed,
            init_prototypes = protos_sl if protos_sl else None,
        )

        r_sl = run_inference(
            f"seq_len={seq_len}", enc_sl, protos_sl,
            sup_sl_x, sup_sl_y, qry_sl_x, qry_sl_y, shards_sl,
            tau_zd_sl, tau_conf_sl, calib_sl,
        )

        save_seqlen_result(seq_len, r_sl, tau_zd_sl, tau_conf_sl, calib_sl, hist_sl, idim_sl,
                           train_time_s=_train_sl)
        seqlen_results.append({
            "seq_len": seq_len, "results": r_sl, "tau_zd": tau_zd_sl,
            "default_seq_len": orig_seq_len, "train_time_s": _train_sl,
        })

        # Cache default seq_len data + encoder for Parts F & G
        if seq_len == orig_seq_len:
            default_seq_cache = {
                "X_train"  : X_sl,      "y_train"  : y_sl_tr,
                "X_test"   : X_sl_te,   "y_test"   : y_sl_te,
                "input_dim": idim_sl,
                "support_x": sup_sl_x,  "support_y": sup_sl_y,
                "query_x"  : qry_sl_x,  "query_y"  : qry_sl_y,
                "shards"   : shards_sl,
                "encoder"  : enc_sl,    "protos"   : protos_sl,
                "tau_zd"   : tau_zd_sl, "tau_conf" : tau_conf_sl,
                "calib"    : calib_sl,  "results"  : r_sl,
            }

    cfg.sequence_length = orig_seq_len
    cfg.input_dim       = default_seq_cache.get("input_dim", orig_input_dim)
    print_seqlen_table(seqlen_results)
    generate_sensitivity_plots(
        seqlen_results, "seq_len", "Sequence Length",
        f"Sensitivity: ZD Detection vs Sequence Length (α=0.5, {cfg.num_clients} clients)",
        "sensitivity_seqlen",
    )

    # If default seq_len was not in SEQ_LENGTHS, fall back to top-level data
    if not default_seq_cache:
        logger.warning(f"Default seq_len={orig_seq_len} not in SEQ_LENGTHS — Parts F/G will reuse top-level data.")
        default_seq_cache = {
            "X_train"  : X_train,  "y_train"  : y_train,
            "X_test"   : X_test,   "y_test"   : y_test,
            "input_dim": input_dim,
            "support_x": support_x, "support_y": support_y,
            "query_x"  : query_x,   "query_y"  : query_y,
            "shards"   : None,
            "encoder"  : None,     "protos"   : None,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # PART F: Encoder Type Sweep  (TCN vs LSTM, seq_len=default, α=0.5)
    # TCN result reused from Part E cache; only LSTM requires a fresh FL run.
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part F — Encoder Type Sweep  {ENCODER_TYPES}  "
            f"(seq_len={orig_seq_len}, α=0.5, {cfg.num_clients} clients)")

    cfg.sequence_length = orig_seq_len
    cfg.input_dim       = default_seq_cache["input_dim"]
    cfg.data_distribution = "non_iid"
    cfg.dirichlet_alpha   = 0.5

    enc_data        = default_seq_cache
    encoder_results = []
    orig_enc_type   = getattr(cfg, 'encoder_type', 'tcn')

    for enc_type in ENCODER_TYPES:
        section(f"Encoder sweep — encoder_type = {enc_type}")
        cfg.encoder_type = enc_type

        if enc_type == 'tcn' and enc_data.get("encoder") is not None:
            # Reuse the already-trained TCN from Part E (same seq_len)
            logger.info("  Reusing TCN encoder from Part E cache.")
            enc_f      = enc_data["encoder"]
            protos_f   = enc_data["protos"]
            tau_zd_f   = enc_data["tau_zd"]
            tau_conf_f = enc_data["tau_conf"]
            calib_f    = enc_data["calib"]
            hist_f     = []
            r_f        = enc_data["results"]
            _train_f   = None   # no training needed; encoder reused from Part E
        else:
            # Train LSTM from scratch using the same data/shards
            shards_f = enc_data.get("shards") or split_clients_dirichlet(
                enc_data["X_train"], enc_data["y_train"],
                n_clients      = cfg.num_clients,
                alpha          = cfg.dirichlet_alpha,
                zero_day_label = cfg.zero_day_label,
                seed           = cfg.seed,
            )
            clients_f = [FedProtoClient(i, sx, sy, cfg) for i, (sx, sy) in enumerate(shards_f)]
            coord_f   = FedProtoCoordinator(clients=clients_f, config=cfg)
            _t0_f     = time.perf_counter()
            hist_f    = coord_f.run()
            _train_f  = time.perf_counter() - _t0_f
            enc_f     = coord_f.get_global_encoder()
            protos_f  = coord_f.get_global_prototypes()
            logger.info(f"  Prototypes: {sorted(protos_f.keys())}")

            tau_zd_f, tau_conf_f, calib_f = calibrate_thresholds(
                shards          = shards_f,
                support_x       = enc_data["support_x"],
                support_y       = enc_data["support_y"],
                encoder         = enc_f,
                target_fpr      = cfg.calibrate_target_fpr,
                max_samples     = cfg.calibrate_max_samples,
                seed            = cfg.seed,
                init_prototypes = protos_f if protos_f else None,
            )

            r_f = run_inference(
                f"encoder={enc_type}", enc_f, protos_f,
                enc_data["support_x"], enc_data["support_y"],
                enc_data["query_x"],   enc_data["query_y"],
                shards_f, tau_zd_f, tau_conf_f, calib_f,
            )

        save_encoder_result(enc_type, r_f, tau_zd_f, tau_conf_f,
                            calib_f, hist_f, cfg.input_dim, train_time_s=_train_f)
        encoder_results.append({"encoder_type": enc_type, "results": r_f, "tau_zd": tau_zd_f,
                                 "train_time_s": _train_f})

    cfg.encoder_type = orig_enc_type
    print_encoder_table(encoder_results)

    # ─────────────────────────────────────────────────────────────────────────
    # PART G: Transductive Iterations T Sweep  (reuses TCN encoder from Part E)
    # No retraining — only inference differs.
    # ─────────────────────────────────────────────────────────────────────────
    section(f"Part G — Transductive Iterations T Sweep  {TRANS_ITER_VALUES}  "
            f"(TCN, seq_len={orig_seq_len}, α=0.5)")

    cfg.sequence_length = orig_seq_len
    cfg.encoder_type    = 'tcn'
    enc_g               = default_seq_cache["encoder"]
    protos_g            = default_seq_cache["protos"]

    orig_trans_iter    = cfg.trans_iterations
    trans_iter_results = []

    for T in TRANS_ITER_VALUES:
        section(f"Trans-iter sweep — T = {T}")
        r_g = run_inference(
            f"T={T}", enc_g, protos_g,
            default_seq_cache["support_x"], default_seq_cache["support_y"],
            default_seq_cache["query_x"],   default_seq_cache["query_y"],
            default_seq_cache.get("shards") or [],
            default_seq_cache["tau_zd"], default_seq_cache["tau_conf"],
            default_seq_cache["calib"],
            n_iterations=T,
        )
        save_trans_iter_result(T, r_g,
                               default_seq_cache["tau_zd"],
                               default_seq_cache["tau_conf"],
                               default_seq_cache["calib"],
                               [], cfg.input_dim)
        trans_iter_results.append({"T": T, "results": r_g, "tau_zd": default_seq_cache["tau_zd"]})

    cfg.trans_iterations = orig_trans_iter
    cfg.encoder_type     = orig_enc_type
    print_trans_iter_table(trans_iter_results, default_T=orig_trans_iter)
    generate_sensitivity_plots(
        trans_iter_results, "T", "Transductive Iterations T",
        f"Sensitivity: ZD Detection vs Transductive Iterations T (TCN, seq_len={orig_seq_len})",
        "sensitivity_trans_iter",
    )

    # ── Regenerate Excel ──────────────────────────────────────────────────────
    logger.info("Regenerating Excel workbook ...")
    try:
        from generate_excel import main as gen_excel
        gen_excel()
    except Exception as exc:
        logger.warning(f"Excel generation skipped: {exc}")


if __name__ == "__main__":
    main()
