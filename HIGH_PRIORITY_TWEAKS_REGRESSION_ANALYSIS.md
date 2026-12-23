# High Priority Tweaks Regression Analysis

## ❌ CRITICAL: Performance Regression Detected

The high priority tweaks made performance **WORSE**, not better. This is a significant regression.

---

## Performance Comparison

### Diagnostic Results (Embedding Quality)

| Metric | Previous (10 rounds) | Current (15 rounds) | Change |
|--------|---------------------|---------------------|--------|
| **Attack samples closer to Attack proto** | 62.64-63.27% ✅ | **28.08-29.29%** ❌ | **-34% to -35%** (MAJOR REGRESSION) |
| **Normal samples closer to Normal proto** | 84.31-84.59% ✅ | 89.94-90.05% ✅ | +5% (improved) |
| **Distance-based classification** | ✅ Correct (>50%) | ❌ Wrong (<50%) | Regression |

### Base Model Performance

| Metric | Previous (10 rounds) | Current (15 rounds) | Change |
|--------|---------------------|---------------------|--------|
| **ROC AUC** | 0.7444-0.7470 ✅ | **0.5907-0.5964** ❌ | **-0.15** (MAJOR REGRESSION) |
| **AUC-PR** | 0.7114-0.7168 ✅ | **0.5918-0.6065** ❌ | **-0.11** (MAJOR REGRESSION) |
| **F1-Score** | 0.6956-0.7009 ✅ | **0.4031-0.4173** ❌ | **-0.29** (MAJOR REGRESSION) |
| **Recall** | 62.83-63.15% ✅ | **28.20-28.27%** ❌ | **-35%** (MAJOR REGRESSION) |
| **Precision** | 0.7750-0.7789 ✅ | 0.7051-0.7092 ⚠️ | -0.07 (minor regression) |

### TTT Model Performance

| Metric | Previous (10 rounds) | Current (15 rounds) | Change |
|--------|---------------------|---------------------|--------|
| **ROC AUC** | 0.8621 ✅ | **0.6305** ❌ | **-0.23** (MAJOR REGRESSION) |
| **AUC-PR** | 0.8722 ✅ | **0.6208** ❌ | **-0.25** (MAJOR REGRESSION) |
| **Recall** | 0.7446 ✅ | **0.4889** ❌ | **-26%** (MAJOR REGRESSION) |
| **Zero-day Recall** | 94.17% ✅ | **96.23%** ✅ | +2% (slight improvement) |

### Zero-Day Detection

| Metric | Previous (10 rounds) | Current (15 rounds) | Change |
|--------|---------------------|---------------------|--------|
| **Zero-day Recall (Base)** | 91.60% ✅ | 86.28% ⚠️ | -5% (minor regression) |
| **Zero-day Recall (TTT)** | 94.17% ✅ | 96.23% ✅ | +2% (improvement) |
| **Zero-day Precision** | 100% ✅ | 100% ✅ | Maintained |

---

## Configuration Changes That Caused Regression

### Changes Made
1. **contrastive_loss_weight**: 1.0 → **1.5** (+50%)
2. **contrastive_margin**: 2.0 → **3.0** (+50%)
3. **ttt_base_steps**: 50 → **300** (+500%)
4. **ttt_adaptation_query_size**: 500 → **2000** (+300%)
5. **num_rounds**: 20 → **15** (-25%)

---

## Root Cause Analysis

### Primary Issue: Contrastive Loss Too Strong

**Problem**: `contrastive_loss_weight=1.5` and `contrastive_margin=3.0` are **too aggressive**.

**Evidence**:
- Attack samples closer to Attack proto: 62.64% → **28.08%** (huge drop)
- Base Model ROC AUC: 0.744 → **0.591** (huge drop)
- Distance-based classification went from correct (>50%) to wrong (<50%)

**Why This Happened**:
1. **Contrastive loss is overwhelming classification loss**: With weight=1.5, contrastive loss dominates, hurting classification performance
2. **Over-separation**: Margin=3.0 may be too large, causing embeddings to be pushed too far apart
3. **Loss imbalance**: The model is focusing too much on separation, not enough on correct classification

### Secondary Issue: TTT Steps May Be Too Many

**Evidence**:
- TTT ROC AUC: 0.862 → **0.630** (huge drop)
- More steps (300 vs 50) didn't help, may have hurt

**Why This May Have Happened**:
1. **Overfitting on query set**: 300 steps with 2000 samples may cause overfitting
2. **Model drift**: Too much adaptation may move model away from optimal state

---

## What Worked Before (10 Rounds)

**Configuration that worked well**:
- **contrastive_loss_weight**: 1.0 ✅
- **contrastive_margin**: 2.0 ✅
- **ttt_base_steps**: 50 (quick test) or 258 (full training) ✅
- **ttt_adaptation_query_size**: 500 (quick test) or 1514 (full training) ✅
- **num_rounds**: 10 ✅

**Results**:
- Attack samples closer to Attack proto: **62.64%** ✅
- Base Model ROC AUC: **0.744** ✅
- TTT Model ROC AUC: **0.862** ✅

---

## Recommendations

### Immediate Action: Revert High Priority Tweaks

1. **Revert contrastive_loss_weight**: 1.5 → **1.0** ✅
2. **Revert contrastive_margin**: 3.0 → **2.0** ✅
3. **Keep TTT tweaks**: 300 steps and 2000 query size may still be beneficial
4. **Keep num_rounds**: 15 is fine (or go back to 10)

### Alternative: Try More Moderate Increases

If we want to try stronger contrastive loss, use **smaller increments**:
1. **contrastive_loss_weight**: 1.0 → **1.2** (not 1.5)
2. **contrastive_margin**: 2.0 → **2.5** (not 3.0)

### Keep What Worked

The **10 rounds configuration** with:
- contrastive_loss_weight=1.0
- contrastive_margin=2.0
- ttt_base_steps=258 (full training)
- ttt_adaptation_query_size=1514 (full training)

This gave excellent results and should be the baseline.

---

## Key Learnings

1. **More is not always better**: Stronger contrastive loss doesn't always help
2. **Balance is critical**: Contrastive loss weight=1.5 is too high, overwhelms classification
3. **Incremental changes**: Should test smaller increments (1.0 → 1.2, not 1.0 → 1.5)
4. **Baseline was good**: 10 rounds with weight=1.0, margin=2.0 was already excellent

---

## Next Steps

1. ✅ **Revert to working configuration** (weight=1.0, margin=2.0, 10-15 rounds)
2. ✅ **Try smaller increments** if we want to push further (1.0 → 1.2, 2.0 → 2.5)
3. ✅ **Keep TTT tweaks separate** (test 300 steps independently)
4. ✅ **Test incrementally** - don't change multiple things at once

---

## Conclusion

The high priority tweaks caused a **major regression**. We should revert to the working configuration (10 rounds, weight=1.0, margin=2.0) and consider smaller incremental improvements if we want to push further.

**The previous configuration (10 rounds, weight=1.0, margin=2.0) was already excellent and should be maintained.**

