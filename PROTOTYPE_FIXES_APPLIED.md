# Prototype Issue Fixes Applied

## Summary

Investigated the ROC-AUC < 50% issue and applied fixes to improve probability calibration and add diagnostic logging.

## Changes Made

### 1. Added Temperature Scaling (HIGH PRIORITY FIX)

**File**: `models/transductive_fewshot_model.py`
**Location**: `forward_with_prototypes()` method, line ~1185

**Change**:
- Added temperature scaling to logit computation
- Changed from: `logits = -distances`
- Changed to: `logits = -distances / temperature` (where `temperature = 2.0`)

**Rationale**:
- Without temperature, large squared distances (e.g., 10.3² = 106.09) become very negative logits (-106.09)
- This makes softmax overconfident (probabilities become 0.998 vs 0.002)
- Temperature scaling makes probabilities less extreme and better calibrated

**Expected Impact**:
- ROC-AUC: 0.53 → 0.60-0.70
- Recall: 16.69% → 30-50%
- Better probability calibration

### 2. Added Distance-Based Diagnostic Logging (HIGH PRIORITY FIX)

**File**: `main.py`
**Location**: `evaluate_base_model_only()` method, after computing logits

**Change**:
- Added comprehensive diagnostic to check which prototype is closer for each class
- Logs:
  - How many Normal samples are closer to Normal vs Attack prototype
  - How many Attack samples are closer to Normal vs Attack prototype
  - Distance-based classification accuracy
  - Mean distances for each class to each prototype

**Rationale**:
- Reveals if samples are closer to the wrong prototype (embedding quality issue)
- Identifies whether the problem is in distance calculation or embedding quality
- Guides further fixes (e.g., if accuracy < 50%, need better model training)

**Expected Output**:
```
🔍 DISTANCE-BASED CLASSIFICATION DIAGNOSTIC:
   Normal samples (32932): X closer to Normal proto, Y closer to Attack proto
   Attack samples (28816): X closer to Normal proto, Y closer to Attack proto
   Normal classification accuracy (by distance): 0.XXXX
   Attack classification accuracy (by distance): 0.XXXX
   Mean distances:
      Normal samples: dist_to_Normal_proto=X.XXXX, dist_to_Attack_proto=X.XXXX
      Attack samples: dist_to_Normal_proto=X.XXXX, dist_to_Attack_proto=X.XXXX
```

### 3. Created Diagnostic Utility

**File**: `diagnose_prototype_issue.py`
**Purpose**: Standalone diagnostic function for comprehensive prototype analysis

## Root Cause Analysis Results

### ✅ Verified Correct

1. **Prototype-to-Label Mapping**: 
   - `prototypes[0]` = Normal (label 0) ✅
   - `prototypes[1]` = Attack (label 1) ✅

2. **Probability Calibration**:
   - Attack samples have higher attack probability (0.1526) than Normal samples (0.1250) ✅
   - Probabilities are NOT inverted ✅

### ⚠️ Identified Issues

1. **Poor Probability Calibration**:
   - Both classes have very low attack probabilities (0.15 vs 0.12)
   - Model predicts "Normal" for almost everything
   - **FIX**: Temperature scaling (applied)

2. **Possible Embedding Quality Issues**:
   - Need to verify if attack samples are closer to Attack prototype
   - **FIX**: Diagnostic logging (applied)

## Next Steps

### 1. Test the Fixes

Run `main.py` and check:
- Does ROC-AUC improve? (Expected: 0.60-0.70)
- Does recall improve? (Expected: 30-50%)
- What does the diagnostic show?

### 2. Analyze Diagnostic Output

Look for:
- **Distance-based accuracy < 50%**: Indicates embedding quality issues
  - **Action**: Improve model training (more epochs, better loss function)
- **Distance-based accuracy > 50%**: Indicates distance calculation or probability calibration issues
  - **Action**: Temperature scaling should help (already applied)

### 3. Tune Temperature Parameter

If results are still poor:
- Try different temperature values: 1.0, 2.0, 5.0, 10.0
- Higher temperature = softer probabilities (less extreme)
- Lower temperature = harder probabilities (more extreme)

### 4. If Embedding Quality is Poor

If diagnostic shows accuracy < 50%:
1. Increase training epochs
2. Improve loss function (e.g., contrastive loss for better embedding separation)
3. Use larger support sets for prototype computation
4. Consider fine-tuning embeddings on validation set

## Files Modified

1. ✅ `models/transductive_fewshot_model.py` - Added temperature scaling
2. ✅ `main.py` - Added diagnostic logging
3. ✅ `diagnose_prototype_issue.py` - Created diagnostic utility
4. ✅ `PROTOTYPE_ISSUE_DEEP_ANALYSIS.md` - Created analysis document
5. ✅ `PROTOTYPE_ISSUE_SUMMARY_AND_FIXES.md` - Created summary document
6. ✅ `PROTOTYPE_FIXES_APPLIED.md` - This document

## Expected Results

### Before Fixes:
- ROC-AUC: 0.5337
- Recall: 16.69%
- Attack probability mean: 0.1526 (too low)

### After Temperature Scaling:
- ROC-AUC: 0.60-0.70 (expected)
- Recall: 30-50% (expected)
- Better probability calibration

### After Diagnostic:
- Will reveal if embedding quality is the issue
- Will guide further fixes

## Testing

Run:
```bash
python main.py
```

Check logs for:
1. `🔍 DISTANCE-BASED CLASSIFICATION DIAGNOSTIC:` section
2. ROC-AUC improvement
3. Recall improvement

## Notes

- Temperature value (2.0) is a hyperparameter and can be tuned
- Diagnostic logging runs once per evaluation (not per batch)
- If diagnostic shows embedding issues, temperature scaling alone won't fix it - need better model training

