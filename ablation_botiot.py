"""
ablation_botiot.py
==================
Thin wrapper that re-runs the full ablation_components.py suite on the
BoT-IoT dataset instead of the default TON-IoT dataset.

Runs in parallel with the TON-IoT ablation:
    python ablation_components.py   ← TON-IoT  (writes → performance_plots/)
    python ablation_botiot.py       ← BoT-IoT  (writes → performance_plots/botiot/)

Strategy
--------
1. Mutate the shared ProtoConfig singleton to dataset='botiot' and call
   __post_init__() so all dataset-specific fields are updated:
       n_way=3, sequence_length=3, inference_k_shot=5,
       zero_day_attack='Reconnaissance', attack_types updated.
   Because ablation_components.py holds a *reference* to the same object
   (not a copy), all mutations propagate automatically when main() runs.

2. Patch ablation_components.RESULT_DIR to 'performance_plots/botiot' so
   BoT-IoT JSON results are stored separately and generate_excel.py can
   load them independently.

3. Call ablation_components.main() — Parts A through G all run unchanged.
"""

import os

# ── Step 1: patch cfg to BoT-IoT BEFORE importing ablation_components ─────────
# ablation_components does `from config_proto import proto_config as cfg`, which
# binds its local `cfg` to the same object.  Mutating (not rebinding) the object
# here makes the change visible inside ablation_components.main().
import config_proto

_cfg = config_proto.proto_config
_cfg.dataset = 'botiot'
_cfg.__post_init__()          # sets n_way=3, seq_len=3, etc.
# BoT-IoT needs FedProto so global prototypes are aggregated and used at inference.
# With fedavg, FL prototypes stay empty → inference uses only 20-shot support → poor accuracy.
_cfg.aggregation_method = 'fedproto'

# ── Step 2: redirect output directory ─────────────────────────────────────────
import ablation_components     # safe to import now; cfg is already patched

BOTIOT_DIR = os.path.join("performance_plots", "botiot")
os.makedirs(BOTIOT_DIR, exist_ok=True)
ablation_components.RESULT_DIR = BOTIOT_DIR

# ── Step 3: run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ablation_components.main()
