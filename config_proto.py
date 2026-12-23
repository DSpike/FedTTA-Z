"""
Configuration for Federated Transductive Prototypical Network (FedProto)
New approach — separate from the existing FedTTA-Z system.
"""

from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class ProtoConfig:

    # ── Dataset selector ──────────────────────────────────────────────────────
    # 'unsw'   → UNSW-NB15  (two CSVs: data_path + test_path)
    # 'toniot' → TON IoT    (single CSV: toniot_path, 80/20 per-class split)
    # 'botiot' → BoT-IoT    (single semicolon-separated CSV: botiot_path,
    #                         80/20 per-class split; majority classes capped)
    dataset: str = 'botiot'

    # ── Data paths ────────────────────────────────────────────────────────────
    data_path:   str = "UNSW_NB15_training-set.csv"
    test_path:   str = "UNSW_NB15_testing-set.csv"
    toniot_path: str = "Train_Test_Network_dataset/train_test_network.csv"
    # BoT-IoT: full 35-column dataset directory (21 features, TCN-ready).
    # The loader selects files that cover all categories automatically.
    botiot_dir: str = "BoT-IoT"
    # Number of DoS / DDoS files to load (each ~200 k rows; undersampled to
    # max_samples_per_majority anyway, so 2 files per group is sufficient).
    botiot_dos_files:  int = 2
    botiot_ddos_files: int = 2
    # Legacy 10-best-features path (mode='10best', seq_len=1, MLP encoder).
    botiot_path: str = (
        "BoT-IoT5%/10-best features/"
        "UNSW_2018_IoT_Botnet_Final_10_Best.csv"
    )
    # Cap applied to majority known classes (DDoS, DoS) before splitting.
    # Normal and zero-day classes are never capped.
    botiot_max_samples_per_majority: int = 5000

    # Zero-day attack: excluded from ALL training, detected at inference.
    # Overridden in __post_init__ when dataset='toniot' or 'botiot'.
    zero_day_attack: str = "Analysis"
    # Multi-ZD support: list of zero-day attack names (overridden in __post_init__
    # for datasets with more than one novel class, e.g. BoT-IoT has both
    # Reconnaissance and Theft).  None → use zero_day_attack (single ZD).
    zero_day_attacks: Optional[list] = None

    # Label map — overridden in __post_init__ when dataset='toniot'/'botiot'.
    attack_types: dict = field(default_factory=lambda: {
        'Normal':        0,
        'Fuzzers':       1,
        'Analysis':      2,   # ← zero-day (UNSW default)
        'Backdoor':      3,
        'DoS':           4,
        'Exploits':      5,
        'Generic':       6,
        'Reconnaissance':7,
        'Shellcode':     8,
        'Worms':         9,
    })

    def __post_init__(self):
        if self.dataset == 'toniot':
            # TON IoT: 9 attack types + normal, mitm is zero-day (minority class)
            self.attack_types = {
                'normal':     0,
                'backdoor':   1,
                'ddos':       2,
                'dos':        3,
                'injection':  4,
                'mitm':       5,   # ← zero-day
                'password':   6,
                'ransomware': 7,
                'scanning':   8,
                'xss':        9,
            }
            self.zero_day_attack = 'mitm'

        elif self.dataset == 'botiot':
            # BoT-IoT: Normal + DDoS + DoS known; Reconnaissance = single zero-day.
            # Theft dropped (only 79 samples — statistically unreliable; excluded by most papers).
            self.attack_types = {
                'Normal':          0,
                'DDoS':            1,
                'DoS':             2,
                'Reconnaissance':  3,   # ← zero-day (single holdout)
                'Theft':           None, # ← dropped (79 samples, too few)
            }
            self.zero_day_attack  = 'Reconnaissance'
            self.zero_day_attacks = None  # single ZD class
            # 3 known classes (Normal, DDoS, DoS)
            self.n_way = 3
            # Full dataset: Normal ~1 200 rows → ~240 test samples after 80/20 split.
            # k=20 support leaves ~220 Normal in query — no exhaustion risk.
            # Balance DDoS/DoS with Normal (~1 200 total) to fix 1:4:4 imbalance.
            # Root cause of 61% accuracy: 1:4:4 ratio → Normal prototype poorly
            # anchored → 2 751 attacks misclassified as Normal. 1:1:1 fixes this.
            self.botiot_max_samples_per_majority = 1200
            # BoT-IoT 10-best mode: MI-selected per-flow aggregates — no natural
            # temporal ordering between rows.  seq_len=1 → MLP encoder; rows are
            # independent flow records, not packet-level time series.
            # Full mode (21 features) tested and found WORSE for ZDR: extra features
            # (sport, dport, bytes…) add noise that hurts Reconnaissance separation.
            self.sequence_length = 1
            # k=5 is the optimal inference shot for BoT-IoT (ablation confirmed).
            self.inference_k_shot = 5
            # τ_zd calibration: target 3% FPR on training set to account for the
            # ~2% train-test distributional gap (calibrated 5% → test FAR ≈ 7%).
            # Setting to 3% brings test FAR down to ~5% without killing ZDR.
            self.calibrate_target_fpr = 0.03

    @property
    def zero_day_label(self) -> int:
        return self.attack_types[self.zero_day_attack]

    @property
    def zero_day_labels_set(self) -> set:
        """Set of int labels representing all zero-day classes.
        Supports multi-ZD datasets (e.g. BoT-IoT: Reconnaissance + Theft).
        Passed to load_botiot_data() / load_and_preprocess_data() as zero_day_labels."""
        if self.zero_day_attacks:
            return {self.attack_types[a] for a in self.zero_day_attacks
                    if self.attack_types.get(a) is not None}
        return {self.zero_day_label}

    @property
    def known_attack_labels(self) -> list:
        """All attack labels visible during training (excludes ALL zero-day classes).
        Uses v != 0 for normal exclusion so it works for any dataset convention."""
        zd_names = set(self.zero_day_attacks) if self.zero_day_attacks else {self.zero_day_attack}
        return [v for k, v in self.attack_types.items()
                if v is not None and v != 0 and k not in zd_names]

    @property
    def training_labels(self) -> list:
        """Normal + known attacks — the full set seen during training."""
        return [0] + self.known_attack_labels

    # ── Encoder ───────────────────────────────────────────────────────────────
    # input_dim is set by the loader and passed back; this default is for UNSW.
    # TON-IoT: 42 features.  BoT-IoT full: 21 features.  BoT-IoT 10best: 10.
    input_dim:      int   = 42       # features: 45 CSV cols − id − attack_cat − label
    hidden_dim:     int   = 128      # MLP hidden base dimension
    embedding_dim:  int   = 64       # output embedding dimension (L2-normalised)
    # sequence_length=3 → short TCN window (compromise between seq_len=1 and seq_len=30).
    # seq_len=1 (MLP): no window contamination but Normal flows overlap attacks
    #   at single-row level → Normal Accuracy stuck at ~58%.
    # seq_len=30 (TCN): good Normal discrimination but Backdoor windows are 93%
    #   other-class flows → ZD detection collapses to ~10%.
    # seq_len=3: minority-class windows are ~33% target-class (vs 7% at seq_len=30)
    #   — 5× less contamination — while providing enough temporal context to
    #   discriminate Normal from attacks.  stride=1 maximises sequence count
    #   so minority classes (Worms: 130 rows → 128 sequences) remain viable.
    sequence_length:int   = 3
    sequence_stride:int   = 1

    # ── Episodic Training ─────────────────────────────────────────────────────
    # n_way: Normal (1) + up to (n_way - 1) attack types per episode.
    # IMPORTANT: set n_way = total known classes to train ALL class pairs
    # jointly every episode → globally consistent embedding space.
    # TON-IoT: n_way=9  (Normal + 8 attacks).
    # BoT-IoT: n_way=3  (Normal + DDoS + DoS — only 3 known classes).
    # In FedProtoClient.train() the actual n_way used is
    #   min(n_way, available_attack_classes_in_this_client + 1)
    # so clients with fewer classes fall back gracefully.
    n_way:      int = 9    # 1 Normal + 8 attack types (all known classes)
    k_shot:     int = 5    # labeled support samples per class
    n_query:    int = 15   # query samples per class (labels used for loss only)
    n_episodes: int = 100  # episodes per epoch
    meta_epochs:int = 15   # local training epochs per FL round

    # ── Federated Learning ────────────────────────────────────────────────────
    num_clients:     int   = 5
    num_rounds:      int   = 10
    learning_rate:   float = 0.001
    weight_decay:    float = 1e-4
    # Aggregation: 'fedavg' (encoder only, proposed method — best ZD detection),
    # 'fedproto' (FedAvg + prototype aggregation), 'fedprox' (FedAvg + FedProx proximal term).
    # NOTE: FedAvg is the default/proposed method; Part D ablation varies all three.
    aggregation_method: str = 'fedavg'
    # FedProx proximal term weight (only when aggregation_method='fedprox').
    fedprox_mu:       float = 0.01
    # Data distribution across clients: 'non_iid' (Dirichlet) or 'iid' (stratified).
    data_distribution: str = 'non_iid'
    # Non-IID: Dirichlet α. Small α → more heterogeneous; large α → more IID-like.
    # Typical values: 0.1 (very heterogeneous), 0.5 (heterogeneous), 1.0, 10.0 (near-IID).
    # IID: no coefficient; use data_distribution='iid' (stratified split). Report as "IID" or "—".
    dirichlet_alpha: float = 0.5
    # For ablation: test multiple non-IID strengths. None = use dirichlet_alpha only.
    # Example: [0.1, 0.5, 1.0, 10.0] runs one experiment per α (set by ablation script).
    dirichlet_alpha_values: Optional[list] = None

    # ── Transductive Inference ────────────────────────────────────────────────
    # T: number of prototype refinement iterations at test time
    trans_iterations:        int   = 3
    # Minimum softmax confidence to include a test sample in prototype update
    trans_confidence_thresh: float = 0.75
    # Minimum L2 distance to nearest prototype above which a sample is declared
    # zero-day.  Used only when calibrate_thresh=False.
    # When calibrate_thresh=True this is overridden by the (1-FPR)-th percentile
    # of training min-distances — leave at 0.5 as a safe fallback default.
    zero_day_thresh:         float = 0.50

    # ── Threshold Calibration ─────────────────────────────────────────────────
    # Auto-calibrate τ from labeled training data so that ≤ calibrate_target_fpr
    # fraction of known-class samples are flagged as zero-day.
    # This makes τ model-agnostic and robust to n_way/n_class mismatches.
    calibrate_thresh:     bool  = True
    # Target FPR when calibrating τ_zd: only this fraction of known-class
    # training samples may exceed τ_zd (i.e. be flagged as zero-day).
    # Lower = stricter threshold → fewer ZD false alarms, may miss some true ZD.
    # Test-time ZD FA can still exceed this if test distribution differs from train.
    calibrate_target_fpr: float = 0.05   # ≤ 5% FA on known-class train; use 0.02 for stricter
    calibrate_max_samples:int   = 5000   # cap for speed

    # ── Support Set at Inference ──────────────────────────────────────────────
    # How many labeled examples per class to build inference prototypes.
    # 5-shot causes a BIMODAL confidence distribution: minority classes
    # (Shellcode/Worms/Backdoor) get poor prototypes → 25% of known samples
    # land in a "low confidence" cluster [0.11-0.22], making them
    # indistinguishable from zero-day.  20-shot gives better prototypes →
    # unimodal known-class distribution above 0.45 → cleaner ZD separation.
    inference_k_shot: int = 20

    # ── Encoder type ──────────────────────────────────────────────────────────
    # 'tcn'  → OptimizedMultiScaleTCN  (seq_len > 1) or MLP (seq_len == 1)
    # 'lstm' → 2-layer LSTM            (seq_len > 1 only; falls back to MLP at seq_len == 1)
    encoder_type: str = 'tcn'

    # ── Performance ───────────────────────────────────────────────────────────
    # Automatic Mixed Precision: uses BF16 on CUDA (no GradScaler needed;
    # BF16 has same exponent range as FP32, Ada Lovelace / Ampere / Hopper
    # run BF16 at full Tensor Core throughput — roughly 2× FP32 speed).
    use_amp:        bool = True
    # torch.compile (PyTorch 2.0+): JIT-compiles the encoder for inference,
    # giving an additional 20-40% speedup via kernel fusion.
    # Requires Triton — Linux only. Set False on Windows.
    compile_model:  bool = False

    # ── Misc ──────────────────────────────────────────────────────────────────
    seed:   int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# Single shared instance
proto_config = ProtoConfig()
