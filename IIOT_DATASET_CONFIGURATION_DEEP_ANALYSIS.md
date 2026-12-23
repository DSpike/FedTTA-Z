# Deep Analysis: IIoT Dataset Configuration with High Class Imbalance

## 🎯 **Executive Summary**

This document provides a comprehensive analysis of how the UNSW-NB15 IIoT dataset is configured and used in this federated learning scenario, with particular focus on handling the **severe class imbalance** (up to 430.8:1 ratio).

---

## 📊 **Dataset Overview: UNSW-NB15**

### **Dataset Characteristics:**
- **Type**: Network traffic dataset for IIoT security
- **Total Samples**: ~175,000 training + ~82,000 testing
- **Features**: 49 features (network flow characteristics)
- **Classes**: 10 classes (1 Normal + 9 Attack types)
- **Primary Challenge**: **Extreme class imbalance**

---

## 🚨 **Class Imbalance Analysis**

### **1. Binary Classification Imbalance (Moderate)**

**Training Data Distribution:**
- **Normal (Class 0)**: 56,000 samples (31.94%)
- **Attack (Class 1)**: 119,341 samples (68.06%)
- **Imbalance Ratio**: **2.13:1** (Attack:Normal)

**Testing Data Distribution:**
- **Normal (Class 0)**: 37,000 samples (44.94%)
- **Attack (Class 1)**: 45,332 samples (55.06%)
- **Imbalance Ratio**: **1.23:1** (Attack:Normal) - **More balanced!**

**Impact:**
- ⚠️ **Training set is Attack-heavy** (2.13:1) → Model learns to predict Attack
- ✅ **Test set is more balanced** (1.23:1) → Better evaluation
- ⚠️ **Distribution shift** between train and test → Generalization challenge

### **2. Multi-Class Attack Imbalance (SEVERE)**

**Training Data Distribution:**

| Attack Category | Samples | Percentage | Imbalance Ratio | Status |
|----------------|---------|------------|-----------------|--------|
| **Normal** | 56,000 | 31.94% | 1.0x (baseline) | ✅ Well-represented |
| **Generic** | 40,000 | 22.81% | 0.71x | ✅ Well-represented |
| **Exploits** | 33,393 | 19.04% | 0.60x | ✅ Well-represented |
| **Fuzzers** | 18,184 | 10.37% | 0.32x | ⚠️ Moderate |
| **DoS** | 12,264 | 6.99% | 0.22x | ⚠️ Moderate |
| **Reconnaissance** | 10,491 | 5.98% | 0.19x | ⚠️ Moderate |
| **Analysis** | 2,000 | 1.14% | 0.04x | 🚨 Under-represented |
| **Backdoor** | 1,746 | 1.00% | 0.03x | 🚨 Under-represented |
| **Shellcode** | 1,133 | 0.65% | 0.02x | 🚨 Under-represented |
| **Worms** | 130 | 0.07% | 0.002x | 🚨 **CRITICAL** |

**Imbalance Statistics:**
- **Maximum**: Normal (56,000 samples)
- **Minimum**: Worms (130 samples)
- **Imbalance Ratio**: **430.8:1** (Normal:Worms) - **EXTREME!**

**Critical Issues:**
1. **Worms**: Only 130 samples (0.07%) - Essentially impossible to learn
2. **Shellcode**: Only 1,133 samples (0.65%) - Very difficult to learn
3. **Backdoor**: Only 1,746 samples (1.00%) - Difficult to learn
4. **Analysis**: Only 2,000 samples (1.14%) - Challenging

---

## 🔧 **Current Configuration & Handling**

### **1. Data Preprocessing Pipeline**

**Location**: `preprocessing/blockchain_federated_unsw_preprocessor.py`

**7-Step Pipeline:**
1. **Data Quality Assessment** - Check for missing values, duplicates
2. **Feature Engineering** - Create flow IDs, extract temporal features
3. **Data Cleaning** - Handle missing values, infinite values, duplicates
4. **Categorical Encoding** - One-hot encoding for categorical features
5. **Feature Selection** - IG + RF hybrid feature selection
6. **Feature Scaling** - StandardScaler normalization
7. **Data Rebalancing** - **ADASYN + RandomUnderSampler** (CRITICAL for imbalance)

### **2. Data Rebalancing Strategy (Step 7)**

**Implementation**: `step7_data_rebalancing_complete()`

**Strategy:**
```python
# Dynamic targets based on median class size
median_class_size = np.median(class_counts)
target_min_samples = int(median_class_size)  # Minimum: median
target_max_samples = 50000  # Maximum: 50k samples

# For each class:
if count < target_min_samples:
    # OVERSAMPLE using ADASYN
    sampling_strategy[class_label] = target_min_samples
elif count > target_max_samples:
    # UNDERSAMPLE using RandomUnderSampler
    sampling_strategy[class_label] = target_max_samples
else:
    # Keep as is
    sampling_strategy[class_label] = count
```

**Oversampling (ADASYN):**
- **Purpose**: Generate synthetic samples for minority classes
- **Method**: Adaptive Synthetic Sampling (better than SMOTE)
- **Target**: Bring minority classes to median class size
- **Example**: Worms (130) → ~10,000 samples (median)

**Undersampling (RandomUnderSampler):**
- **Purpose**: Reduce majority class dominance
- **Method**: Random sampling to reduce count
- **Target**: Cap majority classes at 50k samples
- **Example**: Normal (56,000) → 50,000 samples (capped)

**Result:**
- **Before**: 430.8:1 imbalance ratio
- **After**: ~3-5:1 imbalance ratio (much more manageable)

### **3. Zero-Day Attack Split**

**Configuration**: `config.zero_day_attack = "Backdoor"` (default)

**Process:**
1. **Training Data**: Excludes zero-day attack type completely
2. **Test Data**: Includes zero-day attack type for evaluation
3. **Binary Distribution After Split**:
   - Normal: 56,000 (34.26%)
   - Attack: 107,477 (65.74%)
   - **Imbalance Ratio**: **1.92:1** (Improved from 2.13:1)

**Impact:**
- ✅ **Reduces imbalance** (2.13:1 → 1.92:1)
- ✅ **Creates realistic zero-day scenario**
- ⚠️ **But test set still has different distribution** (1.23:1)

### **4. Federated Learning Distribution**

**Configuration**: `config.dirichlet_alpha = 4.196` (moderate non-IID)

**Dirichlet Distribution:**
- **α = 4.196**: Moderate heterogeneity (balanced non-IID)
- **α = 0.5**: Extreme heterogeneity (very non-IID)
- **α = 10.0**: Near IID (all clients see similar data)

**Client Distribution Example (α = 1.0):**
```
Client 1: 16,800 Normal + 21,495 Attack = 38,295 samples
  Imbalance: 1.28:1 (Attack:Normal) - BALANCED

Client 2: 22,400 Normal + 53,739 Attack = 76,139 samples
  Imbalance: 2.40:1 (Attack:Normal) - MODERATE

Client 3: 16,800 Normal + 32,243 Attack = 49,043 samples
  Imbalance: 1.92:1 (Attack:Normal) - MODERATE
```

**Impact:**
- ✅ **Realistic non-IID scenarios** (different imbalance per client)
- ✅ **Model learns to handle various imbalance levels**
- ⚠️ **Some clients may have extreme imbalance** (if α is low)

---

## 🎯 **Model-Level Imbalance Handling**

### **1. Focal Loss (Primary Loss Function)**

**Location**: `models/transductive_fewshot_model.py` (FocalLoss class)

**Configuration:**
```python
focal_loss_fn = FocalLoss(
    alpha=class_weights,  # Class weights (computed dynamically)
    gamma=2.0,           # Focusing parameter
    reduction='mean'
)
```

**How It Works:**
- **Focuses on hard examples** (misclassified samples)
- **Down-weights easy examples** (well-classified samples)
- **Class weights** compensate for class imbalance
- **Formula**: `FL = -α(1-p_t)^γ log(p_t)`

**Benefits:**
- ✅ Handles class imbalance automatically
- ✅ Focuses learning on difficult samples
- ✅ Reduces impact of majority class dominance

### **2. Effective Class Weights**

**Location**: `models/transductive_fewshot_model.py` (`compute_effective_class_weights()`)

**Method**: "Effective Number of Samples" (Cui et al., 2019)

**Formula:**
```python
# Effective number: E_n = (1 - β^n) / (1 - β)
effective_nums = (1 - beta ** class_counts) / (1 - beta)

# Class weights: w = (1 - β) / E_n
class_weights = (1 - beta) / effective_nums
```

**Configuration:**
- **β = 0.9999**: For extreme imbalance (99%+ majority class)
- **β = 0.999**: For moderate imbalance (90-95% majority class)
- **β = 0.99**: For mild imbalance (80-85% majority class)

**Benefits:**
- ✅ Better than simple inverse frequency weighting
- ✅ Handles extreme imbalance (430.8:1 ratio)
- ✅ Adapts to actual class distribution

### **3. Support Set Balancing**

**Location**: `main.py` (evaluate_base_model_only, _evaluate_base_model)

**Configuration:**
```python
# Balanced support set: 300 Normal + 300 Attack = 600 total
target_per_class = min(config.support_set_size_per_class, len(normal_indices), len(attack_indices))
normal_sample = normal_indices[torch.randperm(len(normal_indices))[:target_per_class]]
attack_sample = attack_indices[torch.randperm(len(attack_indices))[:target_per_class]]
```

**Current Setting:**
- **Before Fix**: 150 per class = 300 total
- **After Fix**: 300 per class = 600 total (2x increase)

**Impact:**
- ✅ **Balanced prototypes** (50/50 Normal/Attack)
- ✅ **More representative** of class distribution
- ✅ **Reduces prototype bias** toward majority class

---

## ⚠️ **Critical Issues Identified**

### **1. Distribution Shift Between Train and Test**

**Problem:**
- **Training**: 2.13:1 imbalance (Attack-heavy)
- **Test**: 1.23:1 imbalance (More balanced)
- **Gap**: Different distributions → Generalization challenge

**Impact:**
- Model trained on Attack-heavy data
- Tested on more balanced data
- **28% gap** between training (84.95%) and test (56.34%) accuracy

**Solution:**
- ✅ Use balanced support sets (already implemented)
- ✅ Increase weight decay (already implemented)
- ⚠️ Consider matching train/test distributions

### **2. Rare Attack Types (Worms, Shellcode, Backdoor)**

**Problem:**
- **Worms**: Only 130 samples (0.07%)
- **Shellcode**: Only 1,133 samples (0.65%)
- **Backdoor**: Only 1,746 samples (1.00%)

**Impact:**
- Model cannot learn these attack types effectively
- Prototypes for rare attacks are unreliable
- Zero-day detection for rare attacks is challenging

**Current Handling:**
- ✅ ADASYN oversampling (brings to median)
- ✅ Effective class weights (compensates for rarity)
- ⚠️ But still challenging with so few original samples

### **3. Support Set Selection**

**Current Approach:**
- Support set: **300 Normal + 300 Attack = 600 samples**
- Source: **Training data** (avoids validation leakage)
- Selection: **Random sampling** (not stratified)

**Issues:**
- ⚠️ **Random sampling** may not represent all attack types
- ⚠️ **Rare attacks** may be missing from support set
- ⚠️ **Prototypes** may not generalize to test distribution

**Recommendation:**
- ✅ Use **stratified sampling** to ensure all attack types represented
- ✅ Increase support set size further (500-1000 per class)
- ✅ Use **validation data** for support set (if no leakage concern)

---

## 🔧 **Recommended Improvements**

### **1. Stratified Support Set Selection**

**Current:**
```python
# Random sampling (may miss rare attacks)
normal_sample = normal_indices[torch.randperm(len(normal_indices))[:target_per_class]]
attack_sample = attack_indices[torch.randperm(len(attack_indices))[:target_per_class]]
```

**Recommended:**
```python
# Stratified sampling (ensures all attack types represented)
from sklearn.model_selection import train_test_split

# For attacks: Stratify by attack type
attack_types = y_train_multiclass[attack_indices]
normal_sample = normal_indices[torch.randperm(len(normal_indices))[:target_per_class]]
attack_sample_stratified = stratified_sample_by_attack_type(attack_indices, attack_types, target_per_class)
```

### **2. Adaptive Support Set Size**

**Current:**
- Fixed: 300 per class = 600 total

**Recommended:**
- **Dynamic**: Based on class distribution
- **Minimum**: 300 per class (current)
- **Maximum**: 1000 per class (for well-represented classes)
- **Rare attacks**: Use all available samples

### **3. Class-Aware Prototype Computation**

**Current:**
- Simple mean: `prototype = embeddings[mask].mean(dim=0)`

**Recommended:**
- **Weighted mean**: Weight by class frequency
- **Multiple prototypes**: K-means clustering for heterogeneous classes
- **Confidence weighting**: Weight by model confidence

### **4. Enhanced Evaluation Metrics**

**Current:**
- Accuracy, F1-score, ROC-AUC

**Recommended:**
- **Balanced accuracy**: Accounts for class imbalance
- **Per-class metrics**: F1-score per attack type
- **Confusion matrix**: Detailed per-class analysis
- **Zero-day specific metrics**: Detection rate for rare attacks

---

## 📊 **Expected Impact of Current Configuration**

### **Training Performance:**
- **Accuracy**: 84.95% (high, but may overfit)
- **Loss**: Decreasing (0.1177 → 0.0058)

### **Test Performance:**
- **Accuracy**: 56.34% (low, generalization issue)
- **Gap**: 28.61% (severe overfitting)

### **Root Causes:**
1. **Distribution shift** (train 2.13:1 vs test 1.23:1)
2. **Insufficient regularization** (weight decay was 1e-4, now 5e-4)
3. **Small support set** (was 300, now 600)
4. **Random support selection** (may not represent test distribution)

---

## 🎯 **Summary & Recommendations**

### **Current Configuration Strengths:**
- ✅ **ADASYN + RandomUnderSampler** rebalancing (handles extreme imbalance)
- ✅ **Focal Loss** with effective class weights (handles imbalance in loss)
- ✅ **Balanced support sets** (50/50 Normal/Attack)
- ✅ **Zero-day split** (improves balance to 1.92:1)

### **Current Configuration Weaknesses:**
- ⚠️ **Distribution shift** (train vs test imbalance differs)
- ⚠️ **Random support selection** (may miss rare attacks)
- ⚠️ **Fixed support set size** (not adaptive to class distribution)
- ⚠️ **Insufficient regularization** (was 1e-4, now improved to 5e-4)

### **Priority Recommendations:**
1. **HIGH**: Use **stratified support set selection** (ensure all attack types)
2. **HIGH**: **Match train/test distributions** (or use test distribution for support)
3. **MEDIUM**: **Increase support set size** further (500-1000 per class)
4. **MEDIUM**: **Adaptive support set** (larger for common classes, all for rare)
5. **LOW**: **Class-aware prototype computation** (weighted mean, multiple prototypes)

---

**Last Updated**: 2026-01-20  
**Focus**: IIoT dataset configuration with high class imbalance  
**Status**: Comprehensive analysis complete

