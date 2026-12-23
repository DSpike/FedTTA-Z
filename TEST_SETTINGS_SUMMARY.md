# Test Settings Summary - Contrastive Loss Fix

## Settings to be Used in This Test

### Federated Learning Configuration
- **num_clients**: 5 (full training - was 3 in quick test)
- **num_rounds**: 10 (full training - was 3 in quick test)
- **local_epochs**: 10

### Meta-Learning Configuration
- **meta_epochs**: 50 (full training - was 20 in quick test)
- **num_meta_tasks**: 100 (full training - was 50 in quick test)
- **k_shot**: 10
- **n_query**: 20

### Contrastive Loss Configuration (NEW FIX - KEY CHANGE)
- **use_contrastive_loss**: True ✅
- **contrastive_loss_weight**: **1.0** ⭐ (INCREASED from 0.2 - 5x stronger)
- **contrastive_margin**: **2.0** ⭐ (INCREASED from 1.0 - 2x larger)
- **contrastive_temperature**: 0.1

### TTT Configuration
- **ttt_base_steps**: 258 (full training - was 50 in quick test)
- **ttt_adaptation_query_size**: 1514 (full training - was 500 in quick test)
- **use_two_phase_ttt**: True

### Validation Configuration
- **max_val_samples**: 1000 (full training - was 500 in quick test)

### Other Key Settings
- **support_set_size_per_class**: 300
- **temperature** (for probability scaling): 2.0 (from previous fix)

## Key Changes from Previous Failed Run

### Previous Run (Full Training, Low Contrastive Loss):
- contrastive_loss_weight: 0.2 ❌ (too low)
- contrastive_margin: 1.0 ❌ (too small)
- Result: ROC AUC = 0.5209, Recall = 3.72% (WORSE than quick test)

### This Run (Full Training, Strong Contrastive Loss):
- contrastive_loss_weight: **1.0** ✅ (5x increase)
- contrastive_margin: **2.0** ✅ (2x increase)
- Expected: Better embedding separation

## Expected Impact

### Diagnostic Target:
- **Attack samples closer to Attack prototype**: 15-16% → **50-70%** (target)
- **Normal samples closer to Normal prototype**: 85-87% → **90-95%** (maintain)

### Performance Targets:
- **ROC AUC**: 0.52 → **0.65-0.75** (target)
- **Recall**: 3.72% → **30-50%** (target)
- **AUC-PR**: 0.42 → **0.60-0.70** (target)
- **F1-Score**: 0.07 → **0.40-0.60** (target)

## Rationale

The diagnostic clearly showed:
- 84-85% of attack samples are closer to Normal prototype (WRONG)
- Only 15-16% of attack samples are closer to Attack prototype (CORRECT)

**Root Cause**: Contrastive loss weight (0.2) was too low - classification loss dominated, so embeddings didn't separate properly.

**Solution**: Increase contrastive loss weight to 1.0 (equal to classification loss) to force better embedding separation.

## What We're Testing

1. **Will stronger contrastive loss fix embedding separation?**
   - Check diagnostic: Are attack samples now closer to Attack prototype?

2. **Will this improve performance?**
   - Check ROC AUC, Recall, F1-Score

3. **Is full training (10 rounds) beneficial with proper loss?**
   - Previous run showed full training made things worse
   - With proper contrastive loss, full training should help

## Success Criteria

✅ **Success**: 
- Attack samples closer to Attack proto: >50%
- ROC AUC: >0.65
- Recall: >30%

❌ **Failure**:
- Attack samples closer to Attack proto: <30%
- ROC AUC: <0.55
- Recall: <10%

