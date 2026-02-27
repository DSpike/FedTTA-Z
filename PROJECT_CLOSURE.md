# Project Closure Report: FedTTA-Z
## Federated Test-Time Adaptation for Zero-Day Attack Detection

**Status:** Closed — Structural limitations identified
**Dataset:** UNSW-NB15 (Training: 175,341 samples | Test: 332 sequences)
**Date:** 2026-02-27

---

## 1. What Was Built

A Federated Learning system (FedAVG, 5 clients, 3 rounds) that trains a TCN-based binary classifier using episodic meta-learning, then applies Test-Time Training (TENT: entropy minimization + diversity preservation) on the unlabeled test set to improve zero-day attack detection.

The system operates as a **binary classifier**: Normal (0) vs Attack (1). All 9 UNSW-NB15 attack categories are collapsed into one label. The zero-day attack type ("Analysis") is excluded from training, then introduced at test time.

---

## 2. Final Performance Results

### Overall Test Set (332 samples: 108 Normal + 187 Known Attacks + 37 Zero-Day)

| Metric | Base Model | TTT Model | Change |
|---|---|---|---|
| Overall Accuracy | 86.75% | 87.95% | +1.20% |
| F1-Score | 90.00% | 91.38% | +1.38% |
| AUC-PR | 89.97% | 95.45% | +5.48% |
| ROC-AUC | 86.29% | 92.74% | +6.45% |
| MCC | 0.705 | 0.719 | +0.014 |

### Broken Down by Sample Type

| Segment | Samples | Base | TTT | Change |
|---|---|---|---|---|
| **Zero-Day Attacks** | 37 | 86.49% | **94.59%** | **+8.10%** |
| **Normal Traffic** | 108 | **83.33%** (90 TN) | 74.07% (80 TN) | **-9.26%** |
| **Known Attacks** (recall) | 187 | 88.77% (166 TP) | 94.65% (177 TP) | +5.88% |
| **Known Attacks** (net accuracy) | 295 | 86.78% | 87.12% | +0.34% |

### Confusion Matrices

```
Base Model (overall):            TTT Model (overall):
  Predicted:  N    A               Predicted:  N    A
  Normal:    [90,  18]             Normal:    [80,  28]   ← 10 more FP
  Attack:    [26, 198]             Attack:    [12, 212]   ← 14 more TP
```

---

## 3. Why the Base Model Is Weak at Known Attack Detection

### 3.1 Binary Classification Destroys Attack-Type Information

The system uses `num_classes=2`. All 9 known attack categories (Fuzzers, Backdoor, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms) are merged into label=1. The model has **no concept of attack types** — it only learns "is this attack-like or normal-like."

This is the most fundamental limitation. The model cannot be strong at detecting *specific* known attacks because it was never trained to distinguish between them. Its only learned boundary is Normal vs. Everything-Else. For known attack detection to be robust, the model needs to learn per-attack-type representations — which binary classification structurally prevents.

### 3.2 Severely Undertrained — 60 Gradient Steps Total

```
meta_epochs = 3
num_meta_tasks = 20
Total gradient steps = 3 × 20 = 60 steps
```

Training accuracy after 3 epochs: **86.17% → 93.14% → 95.43%** — still climbing at epoch 3, meaning the model has not converged. The gap between training accuracy (95.43%) and test accuracy (86.75%) confirms the model is both undertrained and poorly generalized.

A standard supervised deep learning classifier on UNSW-NB15 achieves 97–99% accuracy with full training. The base model achieves only 86.75% because it stops training after 60 steps.

### 3.3 Federated Under-Aggregation (3 Rounds)

```
num_rounds = 3
num_clients = 5
```

FedAVG typically requires 20–50 rounds to converge on non-IID data. With only 3 rounds, the global model is an average of three severely undertrained local models. The global aggregation cannot compensate for the lack of local training.

### 3.4 Episodic Training Does Not Use Prototype-Distance Loss

The `meta_train` training loop computes:
```python
loss = focal_loss(forward(support_x), support_y)
     + focal_loss(forward(query_x), query_y)
```

This is **standard supervised classification**, not metric learning. No prototype distances are computed. No embedding space is shaped to put known attacks near each other or far from normal traffic. The model learns a decision boundary via cross-entropy, not a discriminative metric space. Consequently, the embedding space is not structured for detecting new patterns (zero-day) through geometric reasoning.

### 3.5 Near-IID Federated Distribution (α=100)

```
dirichlet_alpha = 100  # Near-IID
```

Dirichlet α=100 produces nearly identical data distributions across all 5 clients, defeating the purpose of federated heterogeneity simulation. Clients are not learning complementary representations of different attack patterns — they are all learning roughly the same thing.

### Summary: Why Base Model Is Weak at Known Attacks

| Root Cause | Impact |
|---|---|
| Binary classification (num_classes=2) | No per-attack-type discrimination |
| 60 gradient steps total | Model not converged (95.43% train vs 86.75% test) |
| 3 FL rounds only | Global model severely undertrained |
| No prototype-distance loss | Embedding space not discriminative |
| Near-IID clients (α=100) | No complementary learning across clients |

---

## 4. Why TTT Only Helps Zero-Day Detection

### 4.1 Entropy Minimization Is Class-Agnostic

TTT's adaptation objective (TENT):

```
L_TTT = entropy_loss + 0.15 × diversity_loss
      = E[-Σ p·log(p)] + 0.15 × (1 - class_entropy_over_batch)
```

The entropy term makes every sample's prediction more confident. It has **no knowledge of which class is correct**. It cannot distinguish between:
- "I am uncertain about this sample because it is a zero-day attack I have never seen"
- "I am uncertain about this sample because it is borderline normal traffic"

Both types of uncertainty are treated identically — both get pushed toward high confidence.

### 4.2 The Test Set Is 67.5% Attacks — Entropy Minimization Follows the Majority

```
Test set composition:
  108 Normal  (32.5%)
  224 Attacks (67.5%)  ← 187 known + 37 zero-day
```

The minimum-entropy solution on an attack-dominant dataset is to predict "attack" for everything. The diversity loss (weight=0.15) weakly resists this but cannot prevent it — it is 6.7× weaker than the entropy term.

**TTT does not learn what zero-day looks like. It learns that the test set is mostly attacks and adjusts accordingly.** The threshold shifts:

```
Base model threshold: ~0.5 (balanced)
TTT threshold: 0.85 (must be very confident to call something "normal")
```

This threshold collapse is not adaptation — it is distribution fitting.

### 4.3 Zero-Day Samples Are the Most Uncertain — Threshold Collapse Helps Them Specifically

The model was trained without ever seeing "Analysis" attacks. Their embeddings land in uncertain regions of the decision space (probability ≈ 0.5–0.6). Entropy minimization specifically targets high-uncertainty samples and forces commitment.

Since 67.5% of test samples are attacks, the forced commitment is toward "attack." Zero-day samples, being uncertain attacks, get pushed to "attack" predictions:

```
Before TTT: 5 zero-day missed (probability ≈ 0.45–0.55 → classified as Normal)
After TTT:  2 zero-day missed (probability pushed to >0.85 → classified as Attack)
Net gain: +3 zero-day detections → +8.10% zero-day detection rate
```

This is accidental — not the result of the model learning zero-day patterns.

### 4.4 TTT Produces Near-Zero Net Gain on Known Attacks

On the 295 non-zero-day samples:

| | Base | TTT | Change |
|---|---|---|---|
| True Negatives (Normal correct) | 90 | 80 | **-10** (more false alarms) |
| False Positives (Normal → Attack) | 18 | 28 | **+10** (more false alarms) |
| False Negatives (Attack missed) | 21 | 10 | **-11** (fewer misses) |
| True Positives (Attack correct) | 166 | 177 | **+11** (more detections) |
| **Net accuracy change** | 86.78% | 87.12% | **+0.34%** |

TTT catches 11 more known attacks but creates 10 more false alarms on normal traffic. The net accuracy improvement is 0.34% — statistically meaningless. TTT is not improving known attack detection; it is **trading precision for recall** through threshold collapse.

### 4.5 The Diversity Loss Does Not Prevent Class Collapse

```python
diversity_loss = 1.0 - normalized_class_entropy  # batch-level
combined_loss  = entropy_loss + 0.15 * diversity_loss
```

The diversity loss operates at the **batch level** — it checks whether the average prediction across the batch is balanced. A model that predicts 60% attack / 40% normal satisfies the diversity constraint (high batch entropy) even while systematically misclassifying borderline normal samples. Batch-level diversity does not protect individual sample accuracy.

### Summary: Why TTT Only Helps Zero-Day

| Mechanism | Effect on Zero-Day | Effect on Known Attacks | Effect on Normal |
|---|---|---|---|
| Entropy minimization | ✓ Forces uncertain zero-days → "Attack" | ± Marginal recall gain | ✗ Borderline normal → "Attack" |
| Threshold collapse (0.85) | ✓ Zero-days caught | ± Same recall gain | ✗ More false alarms |
| Batch diversity loss | Neutral | Neutral | Neutral |
| **Net effect** | **+8.10% detection** | **+0.34% accuracy** | **-9.26% accuracy** |

---

## 5. The Core Structural Limitation

> **The system was designed, trained, and optimized exclusively for zero-day detection. Every architectural decision — binary classification, zero-day exclusion from training, unsupervised entropy minimization at test time — is calibrated for the single task of detecting one unseen attack type. It is not, and was never, a general-purpose known-attack detection system.**

This is not a bug. It is a design consequence that was not explicitly stated.

The system answers only one question: **"Is this network traffic an attack or not?"** It cannot answer: **"What kind of attack is it?"** or **"Which of these known attack patterns is most active?"**

For known attack detection to be strong, the model would need:
1. Multiclass classification (not binary)
2. Per-attack-type prototype representations in embedding space
3. Sufficient training (not 60 gradient steps)
4. Sufficient FL rounds (not 3)

TTT cannot fix any of these because it operates post-training, unsupervised, on a binary decision boundary.

---

## 6. What the Next Approach Must Address

The analysis above defines exactly what the successor system must do differently:

| Limitation in FedTTA-Z | Requirement for Next System |
|---|---|
| Binary classification — no attack-type discrimination | Multiclass or prototype-per-class representation |
| Entropy minimization — class-agnostic threshold shift | Geometric adaptation — prototype-based inference |
| Zero-day found accidentally by threshold collapse | Zero-day found by detecting new geometric cluster |
| No metric space training — no discriminative embeddings | Prototypical loss — embedding space shaped per class |
| TTT cannot distinguish uncertainty types | Transductive refinement — finds clusters by geometry |
| Known attack detection suffers from FP increase | Prototype distance classifier — no threshold to shift |

The successor approach — **Federated Transductive Prototypical Networks** — addresses all six limitations:

1. **Prototype-per-class** training (not binary cross-entropy): the model learns a discriminative embedding space where each known attack type occupies a distinct region
2. **Prototypical loss** (distance-based, not threshold-based): classification is by nearest prototype in embedding space
3. **Transductive prototype refinement** at inference: zero-day samples cluster geometrically; the refinement loop discovers them without label information
4. **Genuine zero-day detection**: zero-day samples that are far from all known prototypes form their own cluster — this is principled anomaly detection, not accidental threshold collapse
5. **Known attack detection preserved**: known attack prototypes are geometrically stable and not disturbed by threshold shifting
6. **Federated prototype aggregation**: each client contributes local prototypes; the server aggregates them — a natural fit for federated non-IID settings

---

## 7. Conclusion

FedTTA-Z demonstrated that:

- A federated binary classifier with episodic training achieves **86.75% overall accuracy** on the UNSW-NB15 test set — adequate but not strong, due to insufficient training and binary design
- Test-time entropy minimization (TENT) **improves zero-day detection by +8.10%** but does so through threshold collapse, not genuine adaptation — it accidentally benefits from the attack-dominant test distribution
- TTT produces **near-zero net improvement (+0.34%)** on known attack detection and **degrades normal traffic classification by -9.26%**
- The system is structurally limited to zero-day detection and cannot be repaired within the current architecture

These findings provide direct, evidence-based motivation for the next approach: a system that shapes its embedding space through prototypical metric learning and adapts at inference through geometric transductive reasoning — making zero-day detection principled rather than accidental, and preserving strong detection of known attack patterns simultaneously.
