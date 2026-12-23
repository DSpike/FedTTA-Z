# Test: Reverted Configuration Verification

## Purpose

Verify that after reverting the high priority tweaks (which caused regression), we get back to the good performance results.

---

## Configuration

### Reverted Settings (Back to Working)
- **num_rounds**: 15
- **contrastive_loss_weight**: **1.0** (reverted from 1.5)
- **contrastive_margin**: **2.0** (reverted from 3.0)
- **ttt_base_steps**: **50** (reverted from 300)
- **ttt_adaptation_query_size**: **500** (reverted from 2000)

### Other Settings (Unchanged)
- **num_clients**: 3
- **meta_epochs**: 20
- **num_meta_tasks**: 50
- **dirichlet_alpha**: 4.196

---

## Expected Results (Based on 10 Rounds Test)

### Embedding Quality
- **Attack samples closer to Attack proto**: **~62.64%** ✅
- **Normal samples closer to Normal proto**: **~84%** ✅
- **Distance-based classification**: ✅ Correct (>50%)

### Base Model Performance
- **ROC AUC**: **~0.744** ✅
- **AUC-PR**: **~0.712** ✅
- **F1-Score**: **~0.696** ✅
- **Recall**: **~62.83%** ✅

### TTT Model Performance
- **ROC AUC**: **~0.862** ✅
- **AUC-PR**: **~0.872** ✅
- **Recall**: **~74.46%** ✅

### Zero-Day Detection
- **Zero-day Recall (Base)**: **~91.60%** ✅
- **Zero-day Recall (TTT)**: **~94.17%** ✅
- **Zero-day Precision**: **100%** ✅

---

## Comparison: Regression vs Reverted

| Metric | Regression (1.5/3.0) | Expected (1.0/2.0) | Target |
|--------|---------------------|-------------------|--------|
| **Attack closer to Attack proto** | 28.08% ❌ | ~62.64% | >60% |
| **Base ROC AUC** | 0.591 ❌ | ~0.744 | >0.74 |
| **Base Recall** | 28.20% ❌ | ~62.83% | >60% |
| **TTT ROC AUC** | 0.631 ❌ | ~0.862 | >0.85 |
| **Zero-day Recall (Base)** | 86.28% ⚠️ | ~91.60% | >90% |

---

## Success Criteria

✅ **Success**:
- Attack samples closer to Attack proto: >60%
- Base Model ROC AUC: >0.74
- TTT Model ROC AUC: >0.85
- Zero-day Recall: >90%

❌ **Failure**:
- Attack samples closer to Attack proto: <50%
- Base Model ROC AUC: <0.70
- TTT Model ROC AUC: <0.80
- Zero-day Recall: <85%

---

## Log File

All output captured in: `test_reverted_config_verification.log`

---

## Expected Timeline

- **15 rounds**: ~20-25 minutes
- **TTT adaptation**: ~5-10 minutes (50 steps)
- **Total**: ~25-35 minutes

---

## Notes

This test should confirm that the reverted configuration (contrastive_loss_weight=1.0, contrastive_margin=2.0) restores the good performance we had before the regression.

If results match expected performance, it confirms:
1. The regression was caused by too strong contrastive loss (1.5/3.0)
2. The working configuration (1.0/2.0) is indeed optimal
3. We should stick with the reverted settings

