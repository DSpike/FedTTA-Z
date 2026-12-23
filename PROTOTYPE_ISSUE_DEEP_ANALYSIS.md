# Prototype-Based Classification Issue: ROC-AUC < 50% Deep Analysis

## Executive Summary

The base model shows **ROC-AUC of 0.5337** (barely above random 0.5), indicating severe classification problems. Despite correct prototype-to-label mapping and non-inverted probabilities, the model performs poorly with **90% false negatives** (25,904 missed attacks).

## Problem Statement

### Observed Symptoms
1. **ROC-AUC: 0.5337** (53.37%) - barely better than random guessing
2. **Confusion Matrix**: 25,904 missed attacks (90% false negatives)
3. **Recall: 16.69%** even with threshold 0.1 (should be much higher)
4. **Attack probability mean: 0.1526** for attack samples (too low)
5. **Normal probability mean: 0.1250** for normal samples (too similar)

### Key Evidence from Logs
```
Attack samples (28816) - Mean prob: 0.1526, Median: 0.0000
Normal samples (32932) - Mean prob: 0.1250, Median: 0.0000
✅ Probabilities are correctly calibrated (Attack samples have higher attack probability)
```

**Analysis**: Probabilities are NOT inverted, but they're both very low and too similar. This suggests the model is not confident in its predictions.

## Root Cause Analysis

### Hypothesis 1: Prototype-to-Label Mapping (❌ RULED OUT)

**Status**: ✅ **VERIFIED CORRECT**

From logs:
```
🔍 PROTOTYPE VERIFICATION:
   unique_labels: [0, 1]
   Expected: [0, 1] where 0=Normal, 1=Attack
   prototypes[0] corresponds to label 0
   prototypes[1] corresponds to label 1
   Support set: 300 Normal (label 0), 300 Attack (label 1)
   Prototype[0] should be Normal (label 0)
   Prototype[1] should be Attack (label 1)
```

**Conclusion**: Prototypes are correctly mapped. `prototypes[0]` = Normal, `prototypes[1]` = Attack.

---

### Hypothesis 2: Probability Inversion (❌ RULED OUT)

**Status**: ✅ **VERIFIED CORRECT**

From logs:
```
Attack samples (28816) - Mean prob: 0.1526
Normal samples (32932) - Mean prob: 0.1250
✅ Probabilities are correctly calibrated (Attack samples have higher attack probability)
```

**Conclusion**: Probabilities are NOT inverted. Attack samples correctly have higher attack probability than normal samples.

---

### Hypothesis 3: Distance Calculation Error (⚠️ NEEDS INVESTIGATION)

**Current Implementation** (`models/transductive_fewshot_model.py`, line 1167):
```python
# Compute squared Euclidean distances
distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0) ** 2

# Convert distances to logits (negative squared distances: closer = higher logit)
logits = -distances
```

**Analysis**:
- Uses **squared** Euclidean distance
- Converts to logits via `logits = -distances`
- Applies softmax: `probabilities = torch.softmax(logits, dim=1)`

**Potential Issues**:
1. **No temperature scaling**: Large squared distances (e.g., 10.3² = 106.09) become very negative logits (-106.09), making softmax extremely confident but potentially wrong
2. **Squared vs non-squared**: Squaring amplifies differences, which may not be desirable
3. **Distance magnitude**: If distances are large, the difference between classes may be lost in softmax

**Prototype Quality from Logs**:
```
Euclidean Distance: 10.2993 ✅ GOOD
Cosine Similarity: 0.3445 (lower is better, <0.5 is good)
Normal prototype norm: 9.8138
Attack prototype norm: 7.9843
```

**Conclusion**: Prototypes are well-separated (distance 10.3), but the squared distance conversion may be causing issues.

---

### Hypothesis 4: Embedding Quality Issues (⚠️ LIKELY CAUSE)

**Evidence from Logs**:
```
📊 EMBEDDING QUALITY ANALYSIS:
   ├─ Normal class variance: 0.2484 (lower is better)
   ├─ Attack class variance: 0.5036 (lower is better)
   └─ Inter-class distance: 10.2993 (higher is better, >2.0 is good)
✅ PROTOTYPE QUALITY: EXCELLENT - Well-separated prototypes with low intra-class variance
```

**Analysis**:
- Prototypes are well-separated (10.3 distance)
- Intra-class variance is low (good clustering)
- BUT: Attack samples may still be closer to Normal prototype in embedding space

**Key Question**: Are attack samples actually closer to the Attack prototype or Normal prototype?

**From logs** (zero-day analysis):
```
Zero-day distances to prototypes: mean=[...], std=[...]
Which prototype is closer? (0=first prototype, 1=second prototype): [27, 556]
```

This shows that for zero-day samples, 27 are closer to prototype[0] (Normal) and 556 are closer to prototype[1] (Attack). This is correct behavior for zero-day (they should be closer to Attack).

**However**, we need to check if **known attack samples** are closer to the correct prototype.

---

### Hypothesis 5: Model Training Quality (⚠️ LIKELY CAUSE)

**Evidence**:
- TTT works well (ROC-AUC: 0.8201), suggesting evaluation is correct
- Base model performs poorly (ROC-AUC: 0.5337)
- This suggests the **base model embeddings are not well-learned**

**Possible Causes**:
1. **Insufficient training**: Model may not have learned good embeddings
2. **Embedding space not discriminative**: Normal and Attack embeddings may overlap
3. **Prototype computation from limited support set**: 300 samples per class may not be representative

---

## Diagnostic Findings

### 1. Probability Distribution Analysis

**Attack Samples**:
- Mean P(Attack): 0.1526
- Median: 0.0000
- This is **extremely low** - suggests most attack samples have near-zero attack probability

**Normal Samples**:
- Mean P(Attack): 0.1250
- Median: 0.0000
- Also very low, but slightly lower than attack samples (correct direction)

**Problem**: Both classes have very low attack probabilities, making them hard to distinguish. The model is essentially predicting "Normal" for almost everything.

### 2. Threshold Analysis

**Current threshold**: 0.1 (adaptive, found on validation set)

**Predictions with threshold 0.1**:
- Predicted Normal: 52,544
- Predicted Attack: 9,204
- Actual: Normal=32,932, Attack=28,816

**Analysis**: Even with a very low threshold (0.1), only 9,204 samples are predicted as Attack, but there are 28,816 actual attacks. This means **19,612 attacks are missed** (68% false negative rate).

### 3. Distance-to-Probability Conversion

**Current formula**:
```python
distances_squared = distances ** 2
logits = -distances_squared
probabilities = torch.softmax(logits, dim=1)
```

**Example calculation**:
- If distance to Normal proto = 10.0, distance to Attack proto = 10.3
- Squared: 100.0 vs 106.09
- Logits: -100.0 vs -106.09
- Softmax: exp(-100) / (exp(-100) + exp(-106.09)) ≈ 0.998 (Normal), 0.002 (Attack)

**Problem**: Even a small distance difference (0.3) becomes a huge probability difference (99.8% vs 0.2%) due to squaring and softmax. This makes the model overconfident but potentially wrong.

---

## Recommended Fixes

### Fix 1: Add Temperature Scaling (HIGH PRIORITY)

**Current**:
```python
logits = -distances_squared
probabilities = torch.softmax(logits, dim=1)
```

**Recommended**:
```python
temperature = 2.0  # Or learnable parameter
logits = -distances_squared / temperature
probabilities = torch.softmax(logits, dim=1)
```

**Rationale**: Temperature scaling makes probabilities less extreme, allowing better calibration and threshold selection.

### Fix 2: Use Non-Squared Distances (MEDIUM PRIORITY)

**Current**:
```python
distances = torch.cdist(...) ** 2  # Squared
logits = -distances
```

**Recommended**:
```python
distances = torch.cdist(...)  # Non-squared
logits = -distances / temperature
```

**Rationale**: Non-squared distances are less extreme and may provide better probability calibration.

### Fix 3: Add Diagnostic Logging for Distance Analysis (HIGH PRIORITY)

Add logging to check which prototype is closer for each class:
```python
# After computing distances
closer_proto = torch.argmin(distances, dim=1)  # 0=Normal, 1=Attack

normal_mask = query_labels == 0
attack_mask = query_labels == 1

normal_closer_to_normal = (closer_proto[normal_mask] == 0).sum().item()
normal_closer_to_attack = (closer_proto[normal_mask] == 1).sum().item()
attack_closer_to_normal = (closer_proto[attack_mask] == 0).sum().item()
attack_closer_to_attack = (closer_proto[attack_mask] == 1).sum().item()

logger.info(f"Distance-based classification:")
logger.info(f"  Normal samples: {normal_closer_to_normal} closer to Normal proto, {normal_closer_to_attack} closer to Attack proto")
logger.info(f"  Attack samples: {attack_closer_to_normal} closer to Normal proto, {attack_closer_to_attack} closer to Attack proto")
```

**Rationale**: This will reveal if samples are closer to the wrong prototype, indicating embedding quality issues.

### Fix 4: Improve Model Training (LONG-TERM)

If diagnostic shows that samples are closer to wrong prototypes:
1. Increase training epochs
2. Improve loss function (e.g., contrastive loss for better embedding separation)
3. Use larger support sets for prototype computation
4. Consider fine-tuning embeddings on validation set

### Fix 5: Verify Embedding Quality (IMMEDIATE)

Add embedding quality checks:
```python
# Check if attack samples are actually closer to attack prototype
attack_embeddings = query_embeddings[attack_mask]
normal_embeddings = query_embeddings[normal_mask]

attack_dist_to_attack_proto = torch.cdist(attack_embeddings, prototypes[1:2]).mean().item()
attack_dist_to_normal_proto = torch.cdist(attack_embeddings, prototypes[0:1]).mean().item()

if attack_dist_to_attack_proto > attack_dist_to_normal_proto:
    logger.error("❌ CRITICAL: Attack samples are closer to Normal prototype!")
    logger.error("   This indicates poor embedding quality - model needs more training")
```

---

## Implementation Plan

### Phase 1: Diagnostic (IMMEDIATE)
1. ✅ Add diagnostic script (`diagnose_prototype_issue.py`)
2. ⏳ Integrate diagnostic into `evaluate_base_model_only()`
3. ⏳ Run diagnostic and collect results

### Phase 2: Fixes (HIGH PRIORITY)
1. ⏳ Add temperature scaling to `forward_with_prototypes()`
2. ⏳ Add distance-based classification logging
3. ⏳ Test with different temperature values (1.0, 2.0, 5.0)

### Phase 3: Verification (HIGH PRIORITY)
1. ⏳ Re-run evaluation with fixes
2. ⏳ Verify ROC-AUC improves
3. ⏳ Verify recall improves

### Phase 4: Long-term Improvements (MEDIUM PRIORITY)
1. ⏳ Improve model training if embedding quality is poor
2. ⏳ Consider learnable temperature parameter
3. ⏳ Experiment with different distance metrics (cosine, Manhattan)

---

## Expected Outcomes

### After Fix 1 (Temperature Scaling):
- **Expected ROC-AUC**: 0.60-0.70 (up from 0.53)
- **Expected Recall**: 30-50% (up from 16.69%)
- **Rationale**: Better probability calibration allows better threshold selection

### After Fix 2 (Non-Squared Distances):
- **Expected ROC-AUC**: 0.65-0.75
- **Expected Recall**: 40-60%
- **Rationale**: Less extreme probabilities provide more discriminative power

### After Fix 3 (Embedding Quality Improvement):
- **Expected ROC-AUC**: 0.75-0.85
- **Expected Recall**: 60-80%
- **Rationale**: Better embeddings lead to better prototypes and predictions

---

## Conclusion

The issue is **NOT** prototype swapping or probability inversion. The problem is:

1. **Poor probability calibration**: Due to squared distances and no temperature scaling, probabilities are too extreme and poorly calibrated
2. **Possible embedding quality issues**: Attack samples may be closer to Normal prototype in embedding space (needs verification)
3. **Insufficient model training**: Base model may not have learned discriminative embeddings

**Immediate Action**: Add temperature scaling and diagnostic logging to verify which prototype is closer for each class.

**Long-term Action**: If diagnostic reveals embedding quality issues, improve model training with better loss functions and more epochs.

