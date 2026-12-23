# Three Bar Chart Plots: Evaluation Explanation

## Overview

The system generates **three bar chart plots** that evaluate the Base Model and TTT Model in different ways. This document explains how each plot evaluates the models.

---

## Plot 1: Base Model Performance Bar Chart

### Function: `plot_base_model_performance_barchart`

**Location**: `visualization/performance_visualization.py`, lines 1559-1650

### What It Shows
- **Base Model ONLY** (no TTT comparison)
- Overall performance metrics

### How Base Model is Evaluated

**Test Data**:
- **61,748 samples** (Normal + Known Attacks ONLY)
- Zero-day samples: **EXCLUDED** ❌
- Normal: 32,932 samples ✅
- Known Attacks: 28,816 samples ✅

**Evaluation Method**:
- `evaluate_base_model_only(exclude_zero_day=True)`
- Prototype-based few-shot learning
- Support set: 300 Normal + 300 Attack (from training data)
- Query set: 61,748 filtered test samples

**Metrics Calculated**:
- Accuracy: % of 61,748 samples correctly classified
- Precision: % of predicted attacks that are correct
- Recall: % of actual attacks detected
- F1-Score: Harmonic mean of precision and recall

**Purpose**:
- Shows base model performance on **what it was trained on** (Normal + Known Attacks)
- Fair evaluation (matches training distribution)
- Does NOT include zero-day samples

### Metrics Displayed
- **Accuracy**: Overall accuracy on Normal + Known Attacks
- **Precision**: Precision on Normal + Known Attacks
- **Recall**: Recall on Normal + Known Attacks
- **F1-Score**: F1-Score on Normal + Known Attacks

---

## Plot 2: Performance Comparison with Annotations (Base vs TTT)

### Function: `plot_performance_comparison_with_annotations`

**Location**: `visualization/performance_visualization.py`, lines 831-1040

### What It Shows
- **Base Model vs TTT Model** (side-by-side comparison)
- Overall performance metrics with improvement annotations

### How Base Model is Evaluated

**Test Data**:
- **ALL 62,331 samples** (Normal + Known + Zero-day)
- Zero-day samples: **INCLUDED** ✅
- Normal: 32,932 samples ✅
- Known Attacks: 28,816 samples ✅
- Zero-day: 583 samples ✅

**Evaluation Method**:
- `evaluate_base_model_only(exclude_zero_day=False)`
- Uses `base_evaluation_results_with_zeroday`
- Prototype-based few-shot learning
- Support set: 300 Normal + 300 Attack (from training data)
- Query set: ALL 62,331 test samples (including zero-day)

**Metrics Calculated**:
- Metrics calculated on **ALL 62,331 samples** (Normal + Known + Zero-day)
- Overall performance metrics including zero-day

### How TTT Model is Evaluated

**Test Data**:
- **ALL 62,331 samples** (Normal + Known + Zero-day)
- Zero-day samples: **INCLUDED** ✅
- Normal: 32,932 samples ✅
- Known Attacks: 28,816 samples ✅
- Zero-day: 583 samples ✅

**Evaluation Method**:
- `evaluate_adapted_model(adapted_model)`
- TTT adaptation performed on query set
- Prototype-based few-shot learning
- Support set: 300 Normal + 300 Attack (from training data)
- Query set: ALL 62,331 test samples (after TTT adaptation)

**Metrics Calculated**:
- Metrics calculated on **ALL 62,331 samples** (Normal + Known + Zero-day)
- Overall performance metrics including zero-day

### Metrics Displayed
- **Accuracy**: Overall accuracy on ALL samples
- **Precision**: Precision on ALL samples
- **Recall**: Recall on ALL samples
- **F1-Score**: F1-Score on ALL samples
- **AUC-PR**: Area under Precision-Recall curve (on ALL samples)
- **Zero-Day Detection Rate**: Zero-day recall (from zero-day samples)
- **FAR**: False Alarm Rate (on ALL samples)

### Key Points
- **Both models** tested on **same 62,331 samples** ✅
- **Fair comparison**: Same test set, same context
- Shows **overall performance** including zero-day
- Annotations show **improvement percentages**

---

## Plot 3: Zero-Day Performance Comparison (Base vs TTT)

### Function: `plot_zero_day_performance_comparison`

**Location**: `visualization/performance_visualization.py`, lines 1053-1250

### What It Shows
- **Base Model vs TTT Model** (side-by-side comparison)
- **ONLY zero-day detection performance**

### How Base Model is Evaluated

**Test Data (Input to Model)**:
- **ALL 62,331 samples** (Normal + Known + Zero-day)
- Zero-day samples: **INCLUDED** ✅
- Normal: 32,932 samples ✅
- Known Attacks: 28,816 samples ✅
- Zero-day: 583 samples ✅

**Evaluation Method**:
- `evaluate_base_model_only(exclude_zero_day=False)`
- Uses `base_evaluation_results_with_zeroday`
- Prototype-based few-shot learning
- Support set: 300 Normal + 300 Attack (from training data)
- Query set: ALL 62,331 test samples (including zero-day)

**Metrics Extraction**:
- Predictions made on **ALL 62,331 samples**
- Zero-day samples identified using `zero_day_mask_filtered`
- Zero-day predictions extracted: `zero_day_predictions = base_predictions[zero_day_mask_filtered]`
- Metrics calculated **ONLY on 583 zero-day samples**

### How TTT Model is Evaluated

**Test Data (Input to Model)**:
- **ALL 62,331 samples** (Normal + Known + Zero-day)
- Zero-day samples: **INCLUDED** ✅
- Normal: 32,932 samples ✅
- Known Attacks: 28,816 samples ✅
- Zero-day: 583 samples ✅

**Evaluation Method**:
- `evaluate_adapted_model(adapted_model)`
- TTT adaptation performed on query set
- Prototype-based few-shot learning
- Support set: 300 Normal + 300 Attack (from training data)
- Query set: ALL 62,331 test samples (after TTT adaptation)

**Metrics Extraction**:
- Predictions made on **ALL 62,331 samples**
- Zero-day samples identified using `zero_day_mask_filtered`
- Zero-day predictions extracted: `zero_day_predictions = adapted_predictions[zero_day_mask_filtered]`
- Metrics calculated **ONLY on 583 zero-day samples**

### Metrics Displayed
- **Accuracy**: % of 583 zero-day samples correctly classified
- **Precision**: % of predicted attacks (from 583 zero-day) that are correct
- **Recall**: % of 583 zero-day attacks detected
- **F1-Score**: Harmonic mean from 583 zero-day samples
- **Zero-Day Detection Rate**: Same as Recall (from 583 zero-day samples)

### Key Points
- **Both models** tested on **same 62,331 samples** (realistic scenario)
- **Metrics extracted** from **same 583 zero-day samples** ✅
- **Fair comparison**: Same test set, same zero-day samples
- Shows **zero-day detection capability** specifically
- **Focus**: Unseen attack detection performance

---

## Summary Table

| Plot | Models | Test Data | Zero-Day | Metrics Calculated From | Purpose |
|------|--------|-----------|----------|-------------------------|---------|
| **1. Base Model Bar Chart** | Base only | 61,748 samples | ❌ Excluded | 61,748 samples (Normal + Known) | Show base model performance on training distribution |
| **2. Performance Comparison** | Base vs TTT | 62,331 samples | ✅ Included | 62,331 samples (ALL) | Compare overall performance including zero-day |
| **3. Zero-Day Comparison** | Base vs TTT | 62,331 samples | ✅ Included | **583 zero-day samples ONLY** | Compare zero-day detection capability |

---

## Key Distinctions

### Plot 1: Base Model Only
- **Purpose**: Fair evaluation on training distribution
- **Test data**: Normal + Known Attacks only (no zero-day)
- **Metrics**: Overall performance on seen classes
- **Does NOT include zero-day**

### Plot 2: Overall Performance Comparison
- **Purpose**: Compare overall performance of Base vs TTT
- **Test data**: ALL samples including zero-day
- **Metrics**: Overall performance on ALL samples
- **Includes zero-day** in overall metrics

### Plot 3: Zero-Day Detection Comparison
- **Purpose**: Compare zero-day detection capability
- **Test data**: ALL samples (models see mixed data)
- **Metrics**: **ONLY from zero-day samples** (583 samples)
- **Focus**: Unseen attack detection performance

---

## Evaluation Flow

### For Plot 1 (Base Model Only):
```
Base Model → Test on 61,748 samples (Normal + Known only)
           → Calculate metrics on 61,748 samples
           → Display in bar chart
```

### For Plot 2 (Overall Comparison):
```
Base Model → Test on 62,331 samples (ALL)
           → Calculate metrics on 62,331 samples
           → Display in comparison bar chart
           ↓
TTT Model  → Test on 62,331 samples (ALL)
           → Calculate metrics on 62,331 samples
           → Display in comparison bar chart (side-by-side)
```

### For Plot 3 (Zero-Day Comparison):
```
Base Model → Test on 62,331 samples (ALL)
           → Extract predictions for 583 zero-day samples
           → Calculate metrics ONLY on 583 zero-day samples
           → Display in comparison bar chart
           ↓
TTT Model  → Test on 62,331 samples (ALL)
           → Extract predictions for 583 zero-day samples
           → Calculate metrics ONLY on 583 zero-day samples
           → Display in comparison bar chart (side-by-side)
```

---

## Why Three Different Plots?

1. **Plot 1**: Fair evaluation of base model on what it was trained on
2. **Plot 2**: Overall comparison showing total system performance
3. **Plot 3**: Focused evaluation on zero-day detection (primary goal)

Each plot serves a different purpose and provides complementary insights into model performance.

