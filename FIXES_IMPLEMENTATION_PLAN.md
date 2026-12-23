# Implementation Plan for Base Model, TTT, and Evaluation Fixes

## Status: ✅ Config Already Fixed

### 1. Base Model Configuration (✅ ALREADY FIXED)
- ✅ k_shot = 10 (true few-shot, distributed across 3-5 attack types)
- ✅ n_query = 20 (increased from 10)
- ✅ num_meta_tasks = 100 (increased from 46)
- ✅ meta_epochs = 50 (increased from 22)
- ✅ hidden_dim = 512 (good)
- ✅ embedding_dim = 128 (good)

**No changes needed to config.py** - already optimized!

---

## Priority Fixes Required

### 🔴 PRIORITY 1: Complete Evaluation (Use Full Test Set)

**Issue**: Only 38.6% of test set evaluated (450/1166 samples)

**Fix Required**: Ensure evaluation uses full test set

**Location**: `main.py` - `evaluate_base_model_only()` and `evaluate_adapted_model()`

**Action**: 
- Remove any sampling that reduces test set size
- Ensure all test sequences are evaluated
- Add logging to confirm 100% coverage

---

### 🟠 PRIORITY 2: Fix Base Model Training

**Issue**: Base model accuracy 47.6% (worse than random)

**Potential Causes**:
1. Meta-learning rate too high (0.01 hardcoded)
2. Model architecture may need improvement
3. Training may not be converging properly

**Fixes Needed**:
1. Reduce meta-learning rate from 0.01 to 0.001-0.005
2. Check if model training is completing properly
3. Verify few-shot support set creation is correct

**Location**: `models/transductive_fewshot_model.py` - meta-learning optimizer

---

### 🟡 PRIORITY 3: Implement Two-Phase TTT Properly

**Issue**: Two-phase TTT is configured but not implemented

**Current Situation**: 
- TTT adapts on zero-day samples only (100% zero-day)
- Two-phase TTT needs both known attacks AND zero-day in query set
- Current workflow filters to 100% zero-day, so two-phase doesn't apply

**Options**:
1. **Option A**: Keep 100% zero-day query set (current) - Single-phase TTT is correct
2. **Option B**: Use mixed query set (known + zero-day) - Implement two-phase TTT

**Recommendation**: **Option B** - Use mixed query set and implement two-phase TTT properly

**Implementation**:
- In `adapt_to_test_data()`, check `use_two_phase_ttt` config
- If enabled and query_y_multiclass available:
  - Phase 1: Adapt on known attacks (60% steps)
  - Phase 2: Fine-tune on zero-day (40% steps, 50% LR)
- If disabled or no multiclass labels: Fall back to single-phase

**Location**: `coordinators/simple_fedavg_coordinator.py` - `adapt_to_test_data()`

---

### 🟢 PRIORITY 4: Fix TTT Overfitting

**Issue**: TTT sometimes performs worse than base (-11.44% accuracy)

**Fixes Needed**:
1. Increase diversity weight (currently 0.0 - disabled)
2. Implement early stopping on validation performance
3. Reduce learning rate if overfitting detected
4. Monitor diversity during adaptation

**Location**: TTT adaptation methods in `coordinators/simple_fedavg_coordinator.py`

---

## Implementation Steps

### Step 1: Complete Evaluation ✅
1. Remove any test set sampling in evaluation methods
2. Ensure all test sequences are used
3. Add coverage logging

### Step 2: Fix Base Model Training ✅
1. Reduce meta-learning rate in `transductive_fewshot_model.py`
2. Verify training completion
3. Add training diagnostics

### Step 3: Implement Two-Phase TTT ✅
1. Modify `adapt_to_test_data()` to check `use_two_phase_ttt`
2. Implement Phase 1 (known attacks)
3. Implement Phase 2 (zero-day, lower LR)
4. Add logging for each phase

### Step 4: Fix TTT Overfitting ✅
1. Re-enable diversity weight (set to 0.1-0.2)
2. Add validation performance tracking
3. Implement early stopping on performance degradation
4. Add diversity monitoring

---

## Expected Results After Fixes

### Base Model:
- Accuracy: 47.6% → **80%+**
- ROC-AUC: 0.108 → **0.8+**
- MCC: 0.0 → **0.6+**
- Evaluation Coverage: 38.6% → **100%**

### TTT Model:
- Should outperform base: **Base 80% → TTT 85%+**
- Zero-day improvement: **+10-15%** (not negative)
- Consistent improvement across metrics
- No overfitting (diversity maintained)

---

## Files to Modify

1. **main.py**: Complete evaluation coverage
2. **models/transductive_fewshot_model.py**: Fix meta-learning rate
3. **coordinators/simple_fedavg_coordinator.py**: Implement two-phase TTT, fix overfitting
4. **config.py**: Already fixed ✅

---

## Testing Strategy

After each fix:
1. Run evaluation to check base model performance
2. Run TTT to check improvement
3. Verify evaluation uses full test set
4. Check logs for two-phase TTT execution

---

**Status**: Ready to implement fixes
**Estimated Time**: 2-3 hours for all fixes

