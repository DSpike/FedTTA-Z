# Test: 20 Rounds with Contrastive Loss Fix

## Configuration

### Updated Settings
- **num_rounds**: 10 → **20** (doubled to test if more training helps further)

### Kept Settings
- **num_clients**: 3
- **meta_epochs**: 20
- **num_meta_tasks**: 50
- **contrastive_loss_weight**: 1.0 (FIXED - key improvement)
- **contrastive_margin**: 2.0 (FIXED - key improvement)

## What We're Testing

**Hypothesis**: With 20 rounds (vs 10), we may see:
1. Further improvement in embedding quality (attack samples closer to Attack proto: 62.64% → 70%+)
2. Further improvement in ROC AUC (0.74 → 0.75-0.80)
3. Better overall performance

## Comparison

| Setting | 10 Rounds | 20 Rounds |
|---------|-----------|-----------|
| num_rounds | 10 | **20** |
| contrastive_loss_weight | 1.0 | 1.0 (same) |
| contrastive_margin | 2.0 | 2.0 (same) |
| Previous ROC AUC | 0.7444 | Target: **0.75-0.80** |
| Previous Attack closer to Attack proto | 62.64% | Target: **70%+** |
| Previous F1-Score | 0.6956 | Target: **0.72-0.75** |

## Expected Training Time

- **10 rounds**: ~15-20 minutes
- **20 rounds**: ~30-40 minutes (2x longer)

## Log File

All output captured in: `test_20rounds_contrastive_fix.log`

