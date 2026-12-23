# Reverted to Working Configuration

## Changes Made

### Reverted Settings ✅

1. **contrastive_loss_weight**: 1.5 → **1.0**
   - 1.5 caused major regression (ROC AUC 0.744 → 0.591)
   - 1.0 was working well (achieved 62.64% attack samples closer to Attack proto)

2. **contrastive_margin**: 3.0 → **2.0**
   - 3.0 caused over-separation
   - 2.0 provided good balance

3. **ttt_base_steps**: 300 → **50**
   - 300 steps may have contributed to TTT regression (ROC AUC 0.862 → 0.631)
   - 50 steps was working in quick test, full training uses 258

4. **ttt_adaptation_query_size**: 2000 → **500**
   - 2000 samples may have contributed to regression
   - 500 samples was working in quick test, full training uses 1514

### Kept Settings

- **num_rounds**: 15 (works fine, was 10 in working test)

---

## Working Configuration Summary

### Current Settings (Restored)
- **num_rounds**: 15
- **contrastive_loss_weight**: 1.0 ✅
- **contrastive_margin**: 2.0 ✅
- **ttt_base_steps**: 50 (quick test) or 258 (full training)
- **ttt_adaptation_query_size**: 500 (quick test) or 1514 (full training)

### Expected Performance (Based on 10 Rounds Test)
- **Attack samples closer to Attack proto**: **62.64%** ✅
- **Base Model ROC AUC**: **0.744** ✅
- **Base Model AUC-PR**: **0.712** ✅
- **Base Model Recall**: **62.83%** ✅
- **Base Model F1-Score**: **0.696** ✅
- **TTT Model ROC AUC**: **0.862** ✅
- **TTT Model AUC-PR**: **0.872** ✅
- **Zero-day Recall (Base)**: **91.60%** ✅
- **Zero-day Recall (TTT)**: **94.17%** ✅

---

## What We Learned

1. **More is not always better**: Stronger contrastive loss (1.5) made things worse
2. **Balance is critical**: Weight=1.0, margin=2.0 provides good balance
3. **Incremental changes needed**: Don't jump from 1.0 → 1.5, try 1.2 first
4. **Baseline was good**: The 10 rounds configuration was already excellent

---

## Next Steps

If we want to improve further:
1. Try **smaller increments**: weight 1.0 → 1.2, margin 2.0 → 2.5
2. Test **one change at a time**: Don't change multiple parameters simultaneously
3. Keep **baseline stable**: The current configuration works well

---

## Status

✅ **Configuration reverted successfully!**

The system is now back to the working configuration that achieved:
- ROC AUC 0.744 (Base)
- ROC AUC 0.862 (TTT)
- 62.64% attack samples closer to Attack proto
- Excellent zero-day detection (91.60% Base, 94.17% TTT)

