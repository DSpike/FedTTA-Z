# Quick Test with Contrastive Loss Fix

## Settings Being Used

### Quick Test Configuration (Fast)
- **num_clients**: 3 (reduced from 5)
- **num_rounds**: 3 (reduced from 10)
- **meta_epochs**: 20 (reduced from 50)
- **num_meta_tasks**: 50 (reduced from 100)
- **ttt_base_steps**: 50 (reduced from 258)
- **ttt_adaptation_query_size**: 500 (reduced from 1514)
- **max_val_samples**: 500 (reduced from 1000)

### Contrastive Loss Fix (KEY CHANGE - KEPT)
- **use_contrastive_loss**: True ✅
- **contrastive_loss_weight**: **1.0** ⭐ (INCREASED from 0.2 - 5x stronger)
- **contrastive_margin**: **2.0** ⭐ (INCREASED from 1.0 - 2x larger)

### Previous Fixes (Still Active)
- **Temperature scaling**: 2.0 (for probability calibration)
- **Diagnostic logging**: Enabled

## Why This Configuration?

1. **Quick test settings**: Faster iteration (5-10 minutes vs 15-30 minutes)
2. **Strong contrastive loss**: Tests if the fix works without waiting for full training
3. **If it works**: Can then scale up to full training
4. **If it doesn't work**: Can try other approaches faster

## Expected Results

### Diagnostic Target:
- **Attack samples closer to Attack prototype**: 15-16% → **50-70%** (target)
- This is the key metric - if this improves, performance will improve

### Performance Targets:
- **ROC AUC**: 0.52 → **0.60-0.70** (target)
- **Recall**: 3.72% → **25-40%** (target)
- **AUC-PR**: 0.42 → **0.55-0.65** (target)

## Comparison

| Setting | Previous Quick Test | This Test |
|---------|---------------------|-----------|
| Training duration | 3 rounds, 20 epochs | 3 rounds, 20 epochs |
| Contrastive weight | 0.2 ❌ | **1.0** ✅ |
| Contrastive margin | 1.0 ❌ | **2.0** ✅ |
| Previous ROC AUC | 0.5519 | Target: **0.60-0.70** |
| Previous Recall | 19.39% | Target: **25-40%** |

## What We're Testing

**Hypothesis**: Stronger contrastive loss (weight=1.0, margin=2.0) will force better embedding separation even with quick test settings.

**Success Criteria**:
- ✅ Attack samples closer to Attack proto: >50%
- ✅ ROC AUC: >0.60
- ✅ Recall: >25%

**Failure Criteria**:
- ❌ Attack samples closer to Attack proto: <30%
- ❌ ROC AUC: <0.55
- ❌ Recall: <15%

## Log File

All output is being captured in: `test_quick_contrastive_fix.log`

