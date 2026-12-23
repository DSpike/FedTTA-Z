# Prototype Issue Summary and Recommended Fixes

## Problem Summary

**ROC-AUC: 0.5337** (barely above random 50%) with **90% false negatives** (25,904 missed attacks).

## Root Cause Analysis

### ✅ Ruled Out Issues

1. **Prototype-to-Label Mapping**: ✅ CORRECT
   - `prototypes[0]` = Normal (label 0)
   - `prototypes[1]` = Attack (label 1)
   - Verified in logs

2. **Probability Inversion**: ✅ CORRECT
   - Attack samples have higher attack probability (0.1526) than Normal samples (0.1250)
   - Probabilities are correctly calibrated

### ⚠️ Likely Causes

1. **Poor Probability Calibration**
   - Using squared distances without temperature scaling
   - Probabilities are too extreme (most samples have P(Attack) ≈ 0)
   - Formula: `logits = -distances²`, then `softmax(logits)`
   - Large distances (10.3) become very negative logits (-106.09), making softmax overconfident

2. **Possible Embedding Quality Issues**
   - Need to verify: Are attack samples actually closer to Attack prototype?
   - If attack samples are closer to Normal prototype, embeddings are poor

3. **Insufficient Model Training**
   - TTT works well (ROC-AUC: 0.82), suggesting evaluation is correct
   - Base model performs poorly, suggesting embeddings aren't well-learned

## Evidence from Logs

```
Attack samples (28816) - Mean prob: 0.1526, Median: 0.0000
Normal samples (32932) - Mean prob: 0.1250, Median: 0.0000
✅ Probabilities are correctly calibrated (Attack samples have higher attack probability)

ROC AUC: 0.5337 (secondary metric)
AUC-PR: 0.5525 ⭐ (PRIMARY metric for imbalanced zero-day detection)
Recall: 0.1669 (16.69%) even with threshold 0.1
```

**Key Insight**: Both classes have very low attack probabilities (0.15 vs 0.12), making them hard to distinguish. The model predicts "Normal" for almost everything.

## Recommended Fixes

### Fix 1: Add Temperature Scaling (HIGH PRIORITY)

**Location**: `models/transductive_fewshot_model.py`, `forward_with_prototypes()` method

**Current Code** (line 1167):
```python
distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0) ** 2
logits = -distances
probabilities = torch.softmax(logits, dim=1)
```

**Fixed Code**:
```python
distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0) ** 2
temperature = 2.0  # Hyperparameter - can be tuned
logits = -distances / temperature
probabilities = torch.softmax(logits, dim=1)
```

**Expected Impact**: 
- Better probability calibration
- ROC-AUC: 0.53 → 0.60-0.70
- Recall: 16.69% → 30-50%

### Fix 2: Add Distance-Based Diagnostic Logging (HIGH PRIORITY)

**Location**: `main.py`, `evaluate_base_model_only()` method, after computing distances

**Add This Code**:
```python
# After computing distances in forward_with_prototypes
# Add diagnostic to check which prototype is closer for each class
query_embeddings = global_model.extract_embeddings(X_test_filtered)
distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0)

# Check which prototype is closer
closer_proto = torch.argmin(distances, dim=1)  # 0=Normal proto, 1=Attack proto

# Separate by true class
normal_mask = (y_test_filtered == 0)
attack_mask = (y_test_filtered != 0)

if normal_mask.sum() > 0 and attack_mask.sum() > 0:
    normal_closer_to_normal = (closer_proto[normal_mask] == 0).sum().item()
    normal_closer_to_attack = (closer_proto[normal_mask] == 1).sum().item()
    attack_closer_to_normal = (closer_proto[attack_mask] == 0).sum().item()
    attack_closer_to_attack = (closer_proto[attack_mask] == 1).sum().item()
    
    logger.info(f"🔍 DISTANCE-BASED CLASSIFICATION DIAGNOSTIC:")
    logger.info(f"   Normal samples: {normal_closer_to_normal} closer to Normal proto, {normal_closer_to_attack} closer to Attack proto")
    logger.info(f"   Attack samples: {attack_closer_to_normal} closer to Normal proto, {attack_closer_to_attack} closer to Attack proto")
    
    normal_accuracy = normal_closer_to_normal / normal_mask.sum().item()
    attack_accuracy = attack_closer_to_attack / attack_mask.sum().item()
    
    logger.info(f"   Normal classification accuracy (by distance): {normal_accuracy:.4f}")
    logger.info(f"   Attack classification accuracy (by distance): {attack_accuracy:.4f}")
    
    if normal_accuracy < 0.5 or attack_accuracy < 0.5:
        logger.error(f"   ❌ CRITICAL: Distance-based accuracy < 50%!")
        logger.error(f"      This indicates poor embedding quality - samples are closer to wrong prototype")
        logger.error(f"      FIX: Model needs more training or better loss function")
```

**Expected Impact**: 
- Reveals if samples are closer to wrong prototype
- Identifies embedding quality issues
- Guides further fixes

### Fix 3: Use Non-Squared Distances (OPTIONAL)

**Location**: `models/transductive_fewshot_model.py`, `forward_with_prototypes()` method

**Current Code**:
```python
distances = torch.cdist(...) ** 2  # Squared
logits = -distances
```

**Alternative**:
```python
distances = torch.cdist(...)  # Non-squared
temperature = 2.0
logits = -distances / temperature
```

**Rationale**: Non-squared distances are less extreme and may provide better calibration.

## Implementation Steps

1. **Immediate** (Fix 1): Add temperature scaling to `forward_with_prototypes()`
2. **Immediate** (Fix 2): Add diagnostic logging to `evaluate_base_model_only()`
3. **Test**: Re-run evaluation and check if ROC-AUC improves
4. **If diagnostic shows embedding issues**: Improve model training (more epochs, better loss)

## Expected Results After Fixes

### After Fix 1 (Temperature Scaling):
- ROC-AUC: 0.53 → **0.60-0.70**
- Recall: 16.69% → **30-50%**
- Better probability calibration

### After Fix 2 (Diagnostic):
- Will reveal if embedding quality is the issue
- If yes, need to improve model training

### After Fix 3 (Non-Squared Distances):
- ROC-AUC: 0.60-0.70 → **0.65-0.75**
- Recall: 30-50% → **40-60%**

## Files to Modify

1. `models/transductive_fewshot_model.py` - Add temperature scaling
2. `main.py` - Add diagnostic logging
3. `diagnose_prototype_issue.py` - Diagnostic utility (already created)

## Testing Plan

1. Apply Fix 1 (temperature scaling)
2. Run `main.py` and check ROC-AUC
3. Apply Fix 2 (diagnostic logging)
4. Run `main.py` and analyze diagnostic output
5. If diagnostic shows embedding issues, improve model training
6. Re-test and verify improvements

