# Class Imbalance Handling: Current Implementation vs Literature Methods

## 📊 **Current Implementation Analysis**

### **1. Data-Level Strategies**

#### **A. ADASYN Oversampling (Step 7)**

**Location**: `preprocessing/blockchain_federated_unsw_preprocessor.py` (step7_data_rebalancing_complete)

**How It Works:**
```python
# 1. Calculate target samples per class (median-based)
median_count = np.median(class_counts)
target_count = min(median_count * 1.5, max_samples_per_class)

# 2. ADASYN oversampling for minority classes
adasyn = ADASYN(
    sampling_strategy=oversample_strategy,
    random_state=42,
    n_neighbors=5
)
X_resampled, y_resampled = adasyn.fit_resample(X, y)
```

**Configuration:**
- **Target**: Median count × 1.5 (dynamic, adaptive)
- **Max samples**: 50,000 per class (cap to prevent explosion)
- **Method**: ADASYN (Adaptive Synthetic Sampling)
- **Fallback**: SMOTE if ADASYN fails

**Strengths:**
- ✅ **ADASYN is better than SMOTE** (adaptive, focuses on difficult samples)
- ✅ **Dynamic targets** (adapts to dataset, not fixed)
- ✅ **Handles extreme imbalance** (Worms: 130 → median × 1.5)

**Weaknesses:**
- ⚠️ **May struggle with very rare classes** (130 samples → still small)
- ⚠️ **No noise filtering** (may generate noisy samples)

---

#### **B. RandomUnderSampler (Step 7)**

**Location**: `preprocessing/blockchain_federated_unsw_preprocessor.py` (step7_data_rebalancing_complete)

**How It Works:**
```python
# Undersample majority classes to target count
undersampler = RandomUnderSampler(
    sampling_strategy=undersample_strategy,
    random_state=42
)
X_balanced, y_balanced = undersampler.fit_resample(X_resampled, y_resampled)
```

**Configuration:**
- **Target**: Same as oversampling (median × 1.5)
- **Method**: Random undersampling
- **Applied after**: ADASYN oversampling

**Strengths:**
- ✅ **Reduces majority class dominance**
- ✅ **Balances dataset** (both oversample and undersample)

**Weaknesses:**
- ⚠️ **Random undersampling** (may lose important majority samples)
- ⚠️ **No intelligent selection** (RENN would be better)

---

### **2. Model-Level Strategies**

#### **A. Focal Loss (Primary Loss Function)**

**Location**: `models/transductive_fewshot_model.py` (FocalLoss class)

**Configuration:**
```python
focal_loss_fn = FocalLoss(
    alpha=class_weights,  # Effective class weights (Cui et al., 2019)
    gamma=2.0,           # Focusing parameter
    reduction='mean'
)
```

**Formula:**
```
FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
```

**How It Works:**
- **Focuses on hard examples** (misclassified samples)
- **Down-weights easy examples** (well-classified samples)
- **Class weights** compensate for class imbalance
- **γ = 2.0**: Standard focusing parameter

**Strengths:**
- ✅ **Proven method** (Lin et al., 2017)
- ✅ **Handles class imbalance** automatically
- ✅ **Focuses learning** on difficult samples
- ✅ **Reduces impact** of majority class dominance

**Weaknesses:**
- ⚠️ **May overfit** to hard examples if not regularized
- ⚠️ **Requires tuning** γ parameter

---

#### **B. Effective Class Weights (Cui et al., 2019)**

**Location**: `models/transductive_fewshot_model.py` (compute_effective_class_weights)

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

**Current Setting**: β = 0.9999 (extreme imbalance)

**Strengths:**
- ✅ **Better than simple inverse frequency** weighting
- ✅ **Handles extreme imbalance** (430.8:1 ratio)
- ✅ **Adapts to actual class distribution**
- ✅ **Advanced method** (better than most papers)

**Weaknesses:**
- ⚠️ **Requires tuning** β parameter
- ⚠️ **May over-weight** very rare classes

---

#### **C. Support Set Balancing**

**Location**: `main.py` (evaluate_base_model_only, _evaluate_base_model)

**Configuration:**
```python
# Balanced support set: 300 Normal + 300 Attack = 600 total
target_per_class = min(
    config.support_set_size_per_class,  # 300
    len(normal_indices),
    len(attack_indices)
)
normal_sample = normal_indices[torch.randperm(len(normal_indices))[:target_per_class]]
attack_sample = attack_indices[torch.randperm(len(attack_indices))[:target_per_class]]
```

**Current Setting:**
- **Before Fix**: 150 per class = 300 total
- **After Fix**: 300 per class = 600 total (2x increase)

**Strengths:**
- ✅ **Balanced prototypes** (50/50 Normal/Attack)
- ✅ **More representative** of class distribution
- ✅ **Reduces prototype bias** toward majority class

**Weaknesses:**
- ⚠️ **Random selection** (may miss important samples)
- ⚠️ **Fixed size** (not adaptive to class availability)

---

## 📚 **Literature Methods Comparison**

### **Method 1: SMOTE (Most Common)**

**Papers Using**: SAINT-IIoT, EWAD-IIoT, Adaptive Detection, MIX_LSTM

**How It Works:**
- Interpolates between minority class samples
- Creates synthetic samples in feature space
- Standard oversampling method

**Current vs Literature:**
- **Current**: ✅ **ADASYN** (better than SMOTE)
- **Literature**: SMOTE (standard)
- **Status**: ✅ **Current is BETTER**

---

### **Method 2: WGAN-GP (For Extreme Imbalance)**

**Papers Using**: EWAD-IIoT, HybridGuard

**How It Works:**
- Generates synthetic samples using Wasserstein GAN
- Better quality than SMOTE/ADASYN interpolation
- Handles extreme imbalance (130 samples)

**Current vs Literature:**
- **Current**: ❌ **Not used**
- **Literature**: WGAN-GP (for extreme cases)
- **Status**: ⚠️ **MISSING - Could help with Worms (130 samples)**

---

### **Method 3: ARL Hybrid Sampling (Advanced)**

**Papers Using**: Improved Detection (2024)

**How It Works:**
- **ADASYN**: Oversampling (same as current)
- **RENN**: Intelligent undersampling (better than RandomUnderSampler)
- **LOF**: Noise filtering (removes outliers)

**Current vs Literature:**
- **Current**: ADASYN + RandomUnderSampler
- **Literature**: ADASYN + RENN + LOF
- **Status**: ⚠️ **Could improve** (RENN + LOF would help)

---

### **Method 4: Class-Weighted Loss**

**Papers Using**: MIX_LSTM, Fed-FeRe

**How It Works:**
- Simple class weights: `weight_i = total_samples / (num_classes * class_i_count)`
- Applied to loss function
- Explicit imbalance handling

**Current vs Literature:**
- **Current**: ✅ **Focal Loss + Effective Weights** (better)
- **Literature**: Class-weighted loss (standard)
- **Status**: ✅ **Current is BETTER**

---

### **Method 5: Attention Mechanisms**

**Papers Using**: SAINT-IIoT, Adaptive Detection, Improved Detection

**How It Works:**
- Attention focuses on important features/time steps
- Helps model focus on rare attack patterns
- Reduces impact of majority class dominance

**Current vs Literature:**
- **Current**: ❌ **Not used**
- **Literature**: Attention (very common)
- **Status**: ⚠️ **MISSING - Could help significantly**

---

## 🎯 **Comparison Table**

| Method | Current Implementation | Literature Standard | Status |
|--------|----------------------|-------------------|--------|
| **Oversampling** | ✅ ADASYN | SMOTE | ✅ **BETTER** |
| **Undersampling** | ⚠️ RandomUnderSampler | RENN (intelligent) | ⚠️ **COULD IMPROVE** |
| **Noise Filtering** | ❌ None | LOF (outlier removal) | ⚠️ **MISSING** |
| **GAN Generation** | ❌ None | WGAN-GP (extreme cases) | ⚠️ **MISSING** |
| **Loss Function** | ✅ Focal Loss | Class-weighted | ✅ **BETTER** |
| **Class Weights** | ✅ Effective Number | Simple inverse | ✅ **BETTER** |
| **Attention** | ❌ None | Attention mechanisms | ⚠️ **MISSING** |
| **Support Set** | ✅ Balanced (300/class) | Balanced | ✅ **GOOD** |

---

## 🔍 **Critical Gaps Identified**

### **1. Missing WGAN-GP for Extreme Minority Classes** 🚨 **HIGH PRIORITY**

**Problem:**
- **Worms**: Only 130 samples (0.07%)
- **Shellcode**: Only 1,133 samples (0.65%)
- **Backdoor**: Only 1,746 samples (1.00%)

**Current Handling:**
- ADASYN oversampling (may struggle with 130 samples)
- Effective class weights (helps but may not be enough)

**Literature Solution:**
- **WGAN-GP** generates high-quality synthetic samples
- **EWAD-IIoT** achieved 94.7% recall using WGAN-GP
- **Better than SMOTE/ADASYN** for extreme cases

**Expected Impact:**
- +3-5% accuracy for rare attack detection
- Better learning of rare attack patterns

---

### **2. Random Undersampling (Not Intelligent)** ⚠️ **MEDIUM PRIORITY**

**Problem:**
- **Current**: RandomUnderSampler (random selection)
- **May lose important majority samples**
- **No intelligent selection**

**Literature Solution:**
- **RENN** (Repeated Edited Nearest Neighbors)
- **Intelligent undersampling** (keeps informative samples)
- **Removes noisy majority samples**

**Expected Impact:**
- +1-2% accuracy improvement
- Better majority class representation

---

### **3. Missing Noise Filtering** ⚠️ **MEDIUM PRIORITY**

**Problem:**
- **No outlier removal** before/after sampling
- **Noisy samples** may confuse model
- **ADASYN may generate noisy samples**

**Literature Solution:**
- **LOF** (Local Outlier Factor)
- **Z-score filtering** (EWAD-IIoT)
- **Removes outliers** that confuse model

**Expected Impact:**
- +1-2% accuracy improvement
- Cleaner training data

---

### **4. Missing Attention Mechanisms** 🚨 **HIGH PRIORITY** (Architecture Issue)

**Problem:**
- **No attention** to focus on important features
- **Cannot focus** on rare attack patterns
- **Majority class dominates** learning

**Literature Solution:**
- **Attention mechanisms** (SAINT-IIoT, Adaptive Detection)
- **Focus on discriminative features**
- **Help with rare class detection**

**Expected Impact:**
- +5-10% accuracy improvement
- Better rare attack detection

**Note**: This is an architecture issue, not just imbalance handling.

---

## 💡 **Recommendations**

### **🔴 CRITICAL (Must Implement):**

1. **Add WGAN-GP for Extreme Minority Classes**
   - **For**: Worms (130), Shellcode (1,133), Backdoor (1,746)
   - **Why**: ADASYN may struggle with very rare classes
   - **Expected**: +3-5% for rare attacks
   - **Priority**: HIGH

2. **Add Attention Mechanisms** (Architecture)
   - **Why**: Focus on rare attack patterns
   - **Expected**: +5-10% accuracy
   - **Priority**: HIGH (but architecture change)

---

### **🟠 HIGH (Should Implement):**

3. **Replace RandomUnderSampler with RENN**
   - **Why**: Intelligent undersampling is better
   - **Expected**: +1-2% accuracy
   - **Priority**: MEDIUM

4. **Add Noise Filtering (LOF)**
   - **Why**: Remove outliers that confuse model
   - **Expected**: +1-2% accuracy
   - **Priority**: MEDIUM

---

### **🟡 MEDIUM (Nice to Have):**

5. **Stratified Support Set Selection**
   - **Why**: Ensure all attack types represented
   - **Expected**: Better prototype quality
   - **Priority**: LOW

6. **Adaptive Support Set Size**
   - **Why**: Use all available samples for rare classes
   - **Expected**: Better rare class prototypes
   - **Priority**: LOW

---

## 📊 **Current Implementation Strengths**

### **What We Do Well:**

1. ✅ **ADASYN Oversampling** (better than SMOTE)
2. ✅ **Focal Loss** (proven method)
3. ✅ **Effective Class Weights** (advanced, better than simple weights)
4. ✅ **Balanced Support Sets** (300 per class)
5. ✅ **Dynamic Rebalancing** (adapts to dataset)

### **What We're Missing:**

1. ❌ **WGAN-GP** (for extreme minority)
2. ❌ **RENN** (intelligent undersampling)
3. ❌ **LOF** (noise filtering)
4. ❌ **Attention** (focus on rare patterns)

---

## 🎯 **Priority Implementation Plan**

### **Phase 1: Data-Level Improvements**

1. **Add WGAN-GP for Extreme Minority Classes**
   - Implement WGAN-GP generator
   - Apply to classes with < 1000 samples
   - Generate synthetic samples

2. **Replace RandomUnderSampler with RENN**
   - Implement RENN (Repeated Edited Nearest Neighbors)
   - Intelligent undersampling
   - Keep informative majority samples

3. **Add LOF Noise Filtering**
   - Remove outliers before/after sampling
   - Clean training data
   - Improve model learning

### **Phase 2: Architecture Improvements** (Separate Task)

4. **Add Attention Mechanisms**
   - Self-attention or cross-attention
   - Focus on important features
   - Help with rare class detection

---

## 📋 **Summary**

### **Current Status:**

- ✅ **Good**: ADASYN, Focal Loss, Effective Weights, Balanced Support Sets
- ⚠️ **Could Improve**: Undersampling (RENN), Noise Filtering (LOF)
- ❌ **Missing**: WGAN-GP (extreme minority), Attention (architecture)

### **Key Findings:**

1. **Current implementation is GOOD** (better than most papers in some areas)
2. **Missing WGAN-GP** for extreme minority classes (130 samples)
3. **Missing attention** (but that's architecture, not just imbalance)
4. **Could improve** undersampling and noise filtering

### **Expected Improvements:**

- **WGAN-GP**: +3-5% for rare attacks
- **RENN**: +1-2% overall
- **LOF**: +1-2% overall
- **Total**: +5-9% accuracy improvement

---

**Last Updated**: 2026-01-20  
**Status**: Comprehensive analysis complete  
**Next Step**: Implement WGAN-GP for extreme minority classes

