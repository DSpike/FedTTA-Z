"""
Configuration for Federated Transductive Prototypical Network (FedProto)
New approach — separate from the existing FedTTA-Z system.
"""

from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class ProtoConfig:

    # ── Data ──────────────────────────────────────────────────────────────────
    data_path: str  = "UNSW_NB15_training-set.csv"
    test_path: str  = "UNSW_NB15_testing-set.csv"

    # Zero-day attack: excluded from ALL training, detected at inference
    zero_day_attack: str = "Backdoor"

    # UNSW-NB15 label map  (shared with existing system, read-only)
    attack_types: dict = field(default_factory=lambda: {
        'Normal':        0,
        'Fuzzers':       1,
        'Analysis':      2,
        'Backdoor':      3,   # ← zero-day
        'DoS':           4,
        'Exploits':      5,
        'Generic':       6,
        'Reconnaissance':7,
        'Shellcode':     8,
        'Worms':         9,
    })

    @property
    def zero_day_label(self) -> int:
        return self.attack_types[self.zero_day_attack]

    @property
    def known_attack_labels(self) -> list:
        """All attack labels visible during training (excludes zero-day)."""
        return [v for k, v in self.attack_types.items()
                if k != 'Normal' and k != self.zero_day_attack]

    @property
    def training_labels(self) -> list:
        """Normal + known attacks — the full set seen during training."""
        return [0] + self.known_attack_labels

    # ── Encoder ───────────────────────────────────────────────────────────────
    input_dim:      int   = 42       # features: 45 CSV cols − id − attack_cat − label
    hidden_dim:     int   = 128      # MLP hidden base dimension
    embedding_dim:  int   = 64       # output embedding dimension (L2-normalised)
    # sequence_length=1 → single-row MLP encoder (no TCN).
    # UNSW-NB15 rows are independent connection records — there is no
    # meaningful temporal order between rows, so the TCN sliding window
    # only adds noise (minority-class windows are 94-97% other-class flows).
    # With seq_len=1 every row is its own sample: no contamination, no
    # train-test distribution mismatch, and minority classes like Worms go
    # from 1 noisy sequence to 130 clean single-row samples.
    sequence_length:int   = 1
    sequence_stride:int   = 1

    # ── Episodic Training ─────────────────────────────────────────────────────
    # n_way: Normal (1) + up to (n_way - 1) attack types per episode.
    # IMPORTANT: set n_way = total known classes (9) to train ALL class pairs
    # jointly every episode → globally consistent embedding space.
    # With 5-way, C(8,4)=70 class combinations → many pairs never jointly
    # trained → ~25% of samples land in wrong region → bimodal confidence.
    # In FedProtoClient.train() the actual n_way used is
    #   min(n_way, available_attack_classes_in_this_client + 1)
    # so clients with fewer classes fall back gracefully.
    n_way:      int = 9    # 1 Normal + 8 attack types (all known classes)
    k_shot:     int = 5    # labeled support samples per class
    n_query:    int = 15   # query samples per class (labels used for loss only)
    n_episodes: int = 100  # episodes per epoch
    meta_epochs:int = 10   # local training epochs per FL round

    # ── Federated Learning ────────────────────────────────────────────────────
    num_clients:     int   = 5
    num_rounds:      int   = 10
    learning_rate:   float = 0.001
    weight_decay:    float = 1e-4
    # Non-IID data distribution — α=0.5 gives realistic heterogeneity
    # (α=100 in FedTTA-Z was near-IID; this is intentionally harder)
    dirichlet_alpha: float = 0.5

    # ── Transductive Inference ────────────────────────────────────────────────
    # T: number of prototype refinement iterations at test time
    trans_iterations:        int   = 10
    # Minimum softmax confidence to include a test sample in prototype update
    trans_confidence_thresh: float = 0.75
    # Maximum softmax confidence below which a sample is declared zero-day.
    # Used only when calibrate_thresh=False.
    # NOTE: with 9-class inference this should be ~0.15-0.20, NOT 0.50
    #       (0.50 was calibrated for 5-way training; with 9 classes at inference
    #       the softmax max is much lower for the same geometric separation).
    zero_day_thresh:         float = 0.20

    # ── Threshold Calibration ─────────────────────────────────────────────────
    # Auto-calibrate τ from labeled training data so that ≤ calibrate_target_fpr
    # fraction of known-class samples are flagged as zero-day.
    # This makes τ model-agnostic and robust to n_way/n_class mismatches.
    calibrate_thresh:     bool  = True
    # Allow more aggressive zero-day detection by permitting a higher FPR
    # on known-class training data when calibrating τ_zd.
    calibrate_target_fpr: float = 0.15   # ≤ 15% false alarm on known-class train data
    calibrate_max_samples:int   = 5000   # cap for speed

    # ── Support Set at Inference ──────────────────────────────────────────────
    # How many labeled examples per class to build inference prototypes.
    # 5-shot causes a BIMODAL confidence distribution: minority classes
    # (Shellcode/Worms/Backdoor) get poor prototypes → 25% of known samples
    # land in a "low confidence" cluster [0.11-0.22], making them
    # indistinguishable from zero-day.  20-shot gives better prototypes →
    # unimodal known-class distribution above 0.45 → cleaner ZD separation.
    inference_k_shot: int = 20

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
