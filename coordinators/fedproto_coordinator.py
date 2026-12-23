"""
Federated Transductive Prototypical Network — Coordinator
==========================================================

FedProtoClient  : local episodic training + local prototype computation
FedProtoCoordinator : aggregation driven by config.aggregation_method:

  - fedproto (default): Stage 1 — FedAvg on encoder weights;
                        Stage 2 — prototype aggregation (class-wise weighted mean).
  - fedavg            : Stage 1 — FedAvg on encoder weights only;
                        no prototype aggregation (inference uses support-set prototypes).
  - fedprox           : Stage 1 — FedAvg on encoder weights;
                        local loss includes proximal term (mu/2)*||theta - theta_global||^2;
                        Stage 2 — same prototype aggregation as fedproto.
"""

import copy
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config_proto import ProtoConfig
from models.proto_transductive_model import (
    ProtoEncoder,
    create_proto_episodes,
    prototypical_loss,
    compute_prototypes,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CLIENT
# ─────────────────────────────────────────────────────────────────────────────

class FedProtoClient:
    """
    One federated client.

    Responsibilities:
      - Hold a local data shard (non-IID, zero-day excluded)
      - Train the encoder locally with episodic prototypical loss
      - Return updated weights + local prototypes to the server
    """

    def __init__(self, client_id: int, data_x: torch.Tensor,
                 data_y: torch.Tensor, config: ProtoConfig):
        self.client_id = client_id
        self.data_x    = data_x
        self.data_y    = data_y
        self.config    = config
        self.device    = torch.device(config.device)
        self.model: Optional[ProtoEncoder] = None

    def set_model(self, global_model: ProtoEncoder):
        """Receive the global encoder from the server (deep copy)."""
        self.model = copy.deepcopy(global_model).to(self.device)

    def train(self) -> Tuple[Optional[Dict], Dict[int, torch.Tensor], Dict[int, int]]:
        """
        Run local episodic training for meta_epochs epochs.

        Returns:
            state_dict       : updated encoder weights, or None if no valid
                               episodes were created (client excluded from FedAvg)
            local_prototypes : {class_label: prototype_vector (D,)}
            class_counts     : {class_label: number of local samples}
                               used by server for weighted aggregation
        """
        assert self.model is not None, "Call set_model() before train()."

        cfg    = self.config
        model  = self.model
        device = self.device

        # FedProx: save global state at start of round for proximal term
        use_fedprox = getattr(cfg, 'aggregation_method', 'fedproto') == 'fedprox'
        if use_fedprox:
            mu = getattr(cfg, 'fedprox_mu', 0.01)
            global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # ── AMP setup ─────────────────────────────────────────────────────────
        # BF16 on CUDA: no GradScaler needed (BF16 has the same exponent range
        # as FP32 — no gradient underflow).  Tensor Core throughput ≈ 2× FP32.
        use_amp   = cfg.use_amp and device.type == 'cuda'
        amp_dtype = (torch.bfloat16
                     if (use_amp and torch.cuda.is_bf16_supported())
                     else torch.float16)
        amp_ctx   = lambda: torch.autocast(
            device_type='cuda', dtype=amp_dtype, enabled=use_amp
        )

        # Move local data to device (non_blocking allows CPU→GPU transfer to
        # overlap with other work)
        data_x = self.data_x.to(device, non_blocking=True)
        data_y = self.data_y.to(device, non_blocking=True)

        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.meta_epochs, eta_min=1e-5
        )

        model.train()
        total_loss, total_acc, total_eps = 0.0, 0.0, 0
        total_valid_episodes = 0   # counts actually executed episodes across all epochs

        # Episode creation requires Normal (label=0). If this client has no Normal
        # (can happen with very skewed Dirichlet), skip training.
        if 0 not in data_y.unique().tolist():
            logger.warning(
                f"Client {self.client_id}: Normal class (0) not in shard — skipping training."
            )
            return None, {}, {}

        # Dynamic n_way: use ALL available attack classes in this client's shard
        # (up to cfg.n_way), so every episode covers as many class pairs as possible.
        # This is critical when cfg.n_way = 9: Dirichlet-split clients may not have
        # all 8 attack types, so we fall back to whatever is available.
        avail_attack_labels = [
            int(l) for l in data_y.unique().tolist()
            if int(l) != 0 and int(l) != cfg.zero_day_label
        ]
        n_way_actual = min(cfg.n_way, len(avail_attack_labels) + 1)  # +1 for Normal

        if n_way_actual < 2:
            logger.warning(
                f"Client {self.client_id}: no attack classes in shard, skipping training."
            )
            return model.state_dict(), {}, {}

        if n_way_actual < cfg.n_way:
            logger.info(
                f"Client {self.client_id}: {len(avail_attack_labels)} attack class(es) "
                f"available → using {n_way_actual}-way (requested {cfg.n_way}-way)"
            )

        for epoch in range(cfg.meta_epochs):
            # Fresh episodes each epoch — different random samples
            episodes = create_proto_episodes(
                data_x, data_y,
                n_way         = n_way_actual,
                k_shot        = cfg.k_shot,
                n_query       = cfg.n_query,
                n_episodes    = cfg.n_episodes,
                zero_day_label= cfg.zero_day_label,
                seed          = cfg.seed + self.client_id + epoch,
            )

            if not episodes:
                continue   # no valid episodes this epoch — skip training step

            total_valid_episodes += len(episodes)

            # Pre-transfer all episode tensors to GPU in one pass (avoids
            # per-episode PCIe round-trips inside the hot training loop)
            episodes_gpu = [
                {k: v.to(device, non_blocking=True) for k, v in ep.items()}
                for ep in episodes
            ]

            epoch_loss, epoch_acc = 0.0, 0.0
            for ep in episodes_gpu:
                sx = ep['support_x']   # already on device
                sy = ep['support_y']
                qx = ep['query_x']
                qy = ep['query_y']

                optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()

                # Forward in BF16 via AMP; backward accumulates in FP32
                with amp_ctx():
                    s_emb = model(sx)
                    q_emb = model(qx)
                    loss, acc = prototypical_loss(s_emb, sy, q_emb, qy)
                    # FedProx: add proximal term (mu/2) * ||theta - theta_global||^2
                    if use_fedprox:
                        prox = sum(
                            (p - global_state[k].to(device)).pow(2).sum()
                            for k, p in model.named_parameters()
                            if k in global_state
                        )
                        loss = loss + (mu / 2.0) * prox

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_acc  += acc

            scheduler.step()

            n = len(episodes_gpu) or 1
            avg_loss = epoch_loss / n
            avg_acc  = epoch_acc  / n
            total_loss += avg_loss
            total_acc  += avg_acc
            total_eps  += n

            logger.info(
                f"  Client {self.client_id} | Epoch {epoch+1}/{cfg.meta_epochs} "
                f"| Loss {avg_loss:.4f} | Acc {avg_acc:.4f}"
            )

        if total_valid_episodes == 0:
            logger.warning(
                f"Client {self.client_id}: 0 valid training episodes across all epochs — "
                f"encoder weights will NOT be contributed to FedAvg this round."
            )
        else:
            logger.info(
                f"Client {self.client_id} training done | "
                f"Avg Loss {total_loss/cfg.meta_epochs:.4f} | "
                f"Avg Acc  {total_acc /cfg.meta_epochs:.4f} | "
                f"Total episodes: {total_valid_episodes}"
            )

        # ── Compute local prototypes (no gradient) ────────────────────────
        model.eval()
        with torch.no_grad(), amp_ctx():
            all_emb = model(data_x).float()   # (N, D) — cast to FP32 for stable mean

        local_prototypes: Dict[int, torch.Tensor] = {}
        class_counts:     Dict[int, int]           = {}

        for lbl in self.data_y.unique().tolist():
            if lbl == cfg.zero_day_label:
                continue                       # never expose zero-day prototype
            mask  = (data_y == lbl)
            emb   = all_emb[mask]
            proto = emb.mean(dim=0).cpu()
            local_prototypes[lbl] = proto
            class_counts[lbl]     = int(mask.sum().item())

        # Return None for state_dict if client produced no valid episodes
        # so the coordinator excludes it from FedAvg weight aggregation.
        # Local prototypes are still returned — they are computed from all
        # local data and remain useful for Stage 2 prototype aggregation.
        sd = model.state_dict() if total_valid_episodes > 0 else None
        return sd, local_prototypes, class_counts


# ─────────────────────────────────────────────────────────────────────────────
# COORDINATOR
# ─────────────────────────────────────────────────────────────────────────────

class FedProtoCoordinator:
    """
    Federated server.

    Per round:
      1. Broadcast current global encoder to all clients.
      2. Clients train locally and return (weights, prototypes, counts).
      3. Aggregate encoder weights via FedAvg.
      4. Aggregate prototypes via class-wise weighted mean.
    """

    def __init__(self, clients: List[FedProtoClient], config: ProtoConfig):
        self.clients = clients
        self.config  = config
        self.device  = torch.device(config.device)
        cfg          = config

        # Initialise global encoder
        self.global_model = ProtoEncoder(
            input_dim      = cfg.input_dim,
            hidden_dim     = cfg.hidden_dim,
            embedding_dim  = cfg.embedding_dim,
            sequence_length= cfg.sequence_length,
            encoder_type   = getattr(cfg, 'encoder_type', 'tcn'),
        ).to(self.device)

        # Global prototypes — populated after first round
        # {class_label: prototype_tensor (D,)}
        self.global_prototypes: Dict[int, torch.Tensor] = {}

        self.round_history: List[Dict] = []

    # ── Aggregation helpers ───────────────────────────────────────────────────

    def _fedavg_weights(
        self, state_dicts: List[Dict], client_sizes: List[int]
    ) -> Dict:
        """
        Weighted average of encoder state dicts.
        Weight proportional to each client's dataset size.
        """
        total  = sum(client_sizes)
        avg_sd = copy.deepcopy(state_dicts[0])

        for key in avg_sd:
            avg_sd[key] = torch.zeros_like(avg_sd[key], dtype=torch.float32)
            for sd, size in zip(state_dicts, client_sizes):
                avg_sd[key] += sd[key].float() * (size / total)

        return avg_sd

    def _aggregate_prototypes(
        self,
        all_protos: List[Dict[int, torch.Tensor]],
        all_counts: List[Dict[int, int]],
    ) -> Dict[int, torch.Tensor]:
        """
        Class-wise weighted mean of client prototypes.

        For each class k:
            global_proto_k = Σ_i (n_ik * proto_ik) / Σ_i n_ik
        where n_ik = number of class-k samples at client i.

        Clients that do not have class k do not contribute to its prototype.
        """
        all_labels = set()
        for p in all_protos:
            all_labels.update(p.keys())

        global_protos = {}
        for lbl in all_labels:
            weighted_sum = None
            total_count  = 0

            for proto_dict, count_dict in zip(all_protos, all_counts):
                if lbl not in proto_dict:
                    continue
                n     = count_dict[lbl]
                proto = proto_dict[lbl]
                if weighted_sum is None:
                    weighted_sum = proto.float() * n
                else:
                    weighted_sum = weighted_sum + proto.float() * n
                total_count += n

            if weighted_sum is not None and total_count > 0:
                global_protos[lbl] = torch.nn.functional.normalize(
                    weighted_sum / total_count, dim=-1
                )

        return global_protos

    # ── Main training loop ────────────────────────────────────────────────────

    def run(self) -> Dict:
        """
        Run all federated rounds.

        Returns training history dict with per-round metrics.
        """
        history = {'rounds': []}

        for rnd in range(1, self.config.num_rounds + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"FEDERATED ROUND {rnd}/{self.config.num_rounds}")
            logger.info(f"{'='*60}")

            state_dicts, all_protos, all_counts = [], [], []
            client_sizes = []

            for client in self.clients:
                logger.info(f"\n── Client {client.client_id} ──")
                client.set_model(self.global_model)
                sd, protos, counts = client.train()

                if sd is not None:
                    state_dicts.append(sd)
                    client_sizes.append(int(client.data_y.shape[0]))
                all_protos.append(protos)
                all_counts.append(counts)

            # ── Stage 1: FedAvg on encoder weights ──────────────────────────
            if state_dicts:
                avg_state_dict = self._fedavg_weights(state_dicts, client_sizes)
                self.global_model.load_state_dict(avg_state_dict)
                logger.info(
                    f"\nRound {rnd}: encoder weights aggregated (FedAvg) "
                    f"from {len(state_dicts)}/{len(self.clients)} active clients"
                )
            else:
                logger.warning(
                    f"\nRound {rnd}: no active clients contributed weights — "
                    f"global model unchanged."
                )

            # ── Stage 2: prototype aggregation (skipped when aggregation_method='fedavg') ─
            agg_method = getattr(self.config, 'aggregation_method', 'fedproto')
            if agg_method == 'fedproto':
                self.global_prototypes = self._aggregate_prototypes(
                    all_protos, all_counts
                )
                logger.info(
                    f"Round {rnd}: prototypes aggregated (FedProto) for classes "
                    f"{sorted(self.global_prototypes.keys())}"
                )
            else:
                # FedAvg or FedProx: no prototype aggregation; inference uses support-set only
                self.global_prototypes = {}
                logger.info(
                    f"Round {rnd}: encoder only ({agg_method}); no prototype aggregation"
                )

            round_info = {
                'round':        rnd,
                'n_clients':    len(self.clients),
                'proto_classes': sorted(self.global_prototypes.keys()),
            }
            history['rounds'].append(round_info)
            self.round_history.append(round_info)

        logger.info("\nFederated training complete.")
        return history

    def get_global_encoder(self) -> ProtoEncoder:
        return self.global_model

    def get_global_prototypes(self) -> Dict[int, torch.Tensor]:
        return self.global_prototypes
