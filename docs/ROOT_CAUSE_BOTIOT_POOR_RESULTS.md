# Root cause: Poor BoT-IoT results (e.g. ~61% accuracy) even in IID

## Observed symptoms

- **Log:** `Round 10: encoder only (fedavg); no prototype aggregation`
- **Log:** `FL prototypes for classes: []`
- **Metrics:** Accuracy ~61%, Recall ~60%, MCC ~0.17
- **Confusion:** Many attack samples predicted as Normal (e.g. 2751 attack → predicted Normal)

---

## Cause chain

### 1. Config uses `aggregation_method = 'fedavg'`

**Where:** `config_proto.py` line ~159:

```python
aggregation_method: str = 'fedavg'
```

**Effect:** The coordinator is told to run “encoder only”: FedAvg on encoder weights, **no** prototype aggregation.

---

### 2. Coordinator never fills global prototypes when method is `fedavg`

**Where:** `coordinators/fedproto_coordinator.py` around 391–406:

```python
agg_method = getattr(self.config, 'aggregation_method', 'fedproto')
if agg_method == 'fedproto':
    self.global_prototypes = self._aggregate_prototypes(all_protos, all_counts)
    ...
else:
    # FedAvg or FedProx: no prototype aggregation
    self.global_prototypes = {}   # ← always empty
```

So after every round, `self.global_prototypes` stays `{}`.  
`get_global_prototypes()` therefore returns an **empty dict**.

---

### 3. Inference receives no FL prototypes and falls back to support-set only

**Where:** `ablation_components.py` (e.g. run_inference):

```python
init_prototypes = global_protos if global_protos else None
```

When `global_protos` is `{}`, this is falsy → `init_prototypes = None`.

**Where:** `models/proto_transductive_model.py` (transductive_inference), Phase 1:

```python
if init_prototypes is not None:
    # Use FL prototypes + support blend
    ...
else:
    # Fall back to pure support-set prototypes
    protos, classes = compute_prototypes(support_emb, support_y)
```

So with `aggregation_method='fedavg'`, inference **always** uses the **else** branch: prototypes are built **only** from the test support set (e.g. 20 samples per class × 3 classes = 60 samples for BoT-IoT). No FL-trained prototypes are used.

---

### 4. Why support-set-only hurts BoT-IoT so much

- **BoT-IoT setup:** 3 known classes (Normal, DDoS, DoS); Reconnaissance = zero-day. Dataset is **highly imbalanced** (DDoS/DoS dominate; Normal is a small minority).
- **Training:** With Dirichlet (or similar) we only guarantee a small number of Normal samples per client. The encoder is trained mostly on attack traffic; Normal is under-represented.
- **Test time:** Prototypes are the **mean of 20 support embeddings per class**. The “Normal” prototype is therefore based on only 20 Normal support samples. If the encoder did not learn a tight, well-separated Normal cluster (because Normal was rare in training), many attack embeddings can sit **closer** to this Normal prototype than to the attack prototypes.
- **Result:** The model predicts “Normal” for a large number of attack samples → **2751 attack predicted as Normal** in your run → low attack recall (~60%) and low overall accuracy (~61%). So the poor numbers are a direct consequence of **using only support-set prototypes** on an imbalanced dataset where the encoder was not strongly trained on Normal.

---

## Summary (one sentence)

**Cause:** `aggregation_method='fedavg'` → global prototypes are never computed → inference uses only the small test support set to build prototypes → on BoT-IoT’s imbalanced data and encoder trained with few Normal samples, the Normal prototype is weak and many attacks are classified as Normal, so accuracy and recall are poor (~61%).

---

## Fix (conceptual)

Use **FedProto** for BoT-IoT so that:

1. During FL, prototypes are aggregated from all clients (`aggregation_method='fedproto'`).
2. At inference, `init_prototypes` is non-empty and the model uses **FL prototypes** (optionally blended with support), not support-set-only.

Then the classifier is no longer based on 60 support samples only but on prototypes built from all clients’ training data, which should greatly improve accuracy on BoT-IoT.
