# Test: 10 Rounds with Contrastive Loss Fix

## Configuration

### Updated Settings
- **num_rounds**: 3 → **10** (increased to test if more training helps)

### Kept Settings
- **num_clients**: 3 (quick test)
- **meta_epochs**: 20 (quick test)
- **num_meta_tasks**: 50 (quick test)
- **contrastive_loss_weight**: 1.0 (FIXED - key improvement)
- **contrastive_margin**: 2.0 (FIXED - key improvement)

## What We're Testing

**Hypothesis**: With strong contrastive loss (weight=1.0), more training rounds (10 vs 3) should:
1. Improve embedding quality further
2. Push attack samples closer to Attack prototype >50%
3. Potentially improve ROC AUC and Recall

## Comparison

| Setting | Previous (3 rounds) | Current (10 rounds) |
|---------|---------------------|---------------------|
| num_rounds | 3 | **10** |
| contrastive_loss_weight | 1.0 | 1.0 (same) |
| contrastive_margin | 2.0 | 2.0 (same) |
| Previous ROC AUC | 0.6286 | Target: **0.65-0.75** |
| Previous Recall | 90.57% | Target: **Maintain or improve** |
| Attack closer to Attack proto | 48.62% | Target: **>50%** |

## Expected Results

### If More Rounds Help:
- Attack samples closer to Attack proto: 48.62% → **50-60%**
- ROC AUC: 0.63 → **0.65-0.70**
- Recall: 90.57% → **Maintain or improve**

### If More Rounds Don't Help:
- Similar performance to 3 rounds
- Suggests contrastive loss fix is the key, not training duration

## Expected Training Time

- **3 rounds**: ~5-10 minutes
- **10 rounds**: ~15-20 minutes (3x longer)

## Log File

All output captured in: `test_10rounds_contrastive_fix.log`

