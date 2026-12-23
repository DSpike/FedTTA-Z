# Test: 15 Rounds with High Priority Tweaks

## Configuration Changes

### High Priority Tweaks Applied ⭐

| Parameter | Previous | New | Change |
|-----------|----------|-----|--------|
| **contrastive_loss_weight** | 1.0 | **1.5** | +50% |
| **contrastive_margin** | 2.0 | **3.0** | +50% |
| **ttt_base_steps** | 50 | **300** | +500% (6x) |
| **ttt_adaptation_query_size** | 500 | **2000** | +300% (4x) |
| **num_rounds** | 20 | **15** | -25% (balanced) |

### Other Settings (Kept)
- **num_clients**: 3
- **meta_epochs**: 20
- **num_meta_tasks**: 50
- **ttt_batch_size**: 16
- **ttt_lr**: 0.000152

## Rationale

### Contrastive Loss Weight: 1.0 → 1.5
- Previous (1.0) achieved 62.64% attack samples closer to Attack proto
- Higher weight (1.5) should push to 70%+
- Forces even stronger embedding separation

### Contrastive Margin: 2.0 → 3.0
- Larger margin = more separation between classes
- Works synergistically with higher contrastive loss weight
- Should improve embedding quality further

### TTT Steps: 50 → 300
- More adaptation steps = better TTT performance
- Previous TTT ROC AUC was 0.862, target: 0.88-0.90
- 300 steps provides substantial adaptation opportunity

### TTT Adaptation Query Size: 500 → 2000
- More query samples = richer adaptation signal
- Better TTT model quality
- 2000 samples provides comprehensive adaptation data

### Rounds: 20 → 15
- Balanced: Enough rounds for good performance, not too slow
- 15 rounds still substantial (vs 10 that worked well)
- Faster iteration while maintaining quality

## Expected Results

### Embedding Quality
- **Attack samples closer to Attack proto**: 62.64% → **70-75%** (target)
- **Normal samples closer to Normal proto**: ~84% → **85-90%** (target)

### Base Model Performance
- **ROC AUC**: 0.744 → **0.78-0.80** (target)
- **AUC-PR**: 0.712 → **0.75-0.78** (target)
- **F1-Score**: 0.696 → **0.72-0.75** (target)
- **Recall**: 62.83% → **65-70%** (target)

### TTT Model Performance
- **ROC AUC**: 0.862 → **0.88-0.90** (target)
- **AUC-PR**: 0.872 → **0.90-0.92** (target)
- **Zero-day Recall**: 94.17% → **95-97%** (target)

### Zero-Day Detection
- **Zero-day Recall**: 91.60% → **93-95%** (target)
- **Zero-day Precision**: 100% (maintain)

## Expected Training Time

- **15 rounds**: ~20-25 minutes
- **TTT adaptation**: Longer due to 300 steps (vs 50 previously)

## Log File

All output captured in: `test_15rounds_high_priority_tweaks.log`

## Success Criteria

✅ **Success**:
- Attack samples closer to Attack proto: >70%
- Base Model ROC AUC: >0.78
- TTT Model ROC AUC: >0.88
- Zero-day Recall: >93%

❌ **Failure**:
- Attack samples closer to Attack proto: <65%
- Base Model ROC AUC: <0.75
- TTT Model ROC AUC: <0.85

## Comparison with Previous Runs

| Setting | 10 Rounds | 15 Rounds (This) |
|---------|-----------|------------------|
| num_rounds | 10 | **15** |
| contrastive_loss_weight | 1.0 | **1.5** |
| contrastive_margin | 2.0 | **3.0** |
| ttt_base_steps | 50 | **300** |
| ttt_adaptation_query_size | 500 | **2000** |
| Previous ROC AUC (Base) | 0.744 | Target: **0.78-0.80** |
| Previous Attack closer to Attack proto | 62.64% | Target: **70-75%** |

