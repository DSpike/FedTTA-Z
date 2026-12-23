# Deep Study: Methods from High-Quality Papers for IIoT Imbalanced Datasets

## 📚 **Purpose**

This document provides a **detailed study** of methods used in high-quality papers for handling IIoT security datasets with severe class imbalance. The focus is on **understanding and analyzing** these methods, not implementing them yet.

---

## 🎯 **Paper 1: SAINT-IIoT (2024)**

**Title**: "SAINT-IIoT: A Secure Attention-based Intrusion Detection System for Industrial Internet of Things"

### **Architecture Design:**

**Components:**
1. **Stacked Autoencoder** (Feature Extraction)
   - Purpose: Learn compressed, meaningful representations
   - Structure: Multiple encoder-decoder layers
   - Output: Reduced-dimensional features (denoised)

2. **Attention-CNN-BiGRU** (Classification)
   - **CNN**: Captures spatial patterns in features
   - **BiGRU**: Captures bidirectional temporal patterns
   - **Attention**: Focuses on important time steps and features
   - **Combination**: CNN extracts patterns → BiGRU models sequences → Attention highlights critical parts

**Key Innovation:**
- **Elk Herd Optimization (EHO)** for feature selection
  - Metaheuristic algorithm to select optimal feature subset
  - Reduces dimensionality while preserving important features
  - More sophisticated than simple threshold-based selection

### **Class Imbalance Handling:**

1. **SMOTE Oversampling**
   - Applied to minority classes before training
   - Standard SMOTE (not ADASYN)
   - Synthetic samples generated in feature space

2. **Architecture-Level Handling**
   - Attention mechanism helps focus on rare attack patterns
   - BiGRU captures temporal patterns that distinguish attacks

### **Preprocessing Pipeline:**

1. **Z-score Normalization**
   - Standardizes features to zero mean, unit variance
   - Helps with feature scaling

2. **Feature Selection (EHO)**
   - Optimizes feature subset using Elk Herd Optimization
   - Reduces noise and irrelevant features

3. **SMOTE**
   - Balances class distribution

### **Results:**
- **Accuracy**: 99%+
- **F1-Score**: 99%+
- **Dataset**: Edge-IIoTset, UNSW-NB15

### **Key Takeaways:**
- ✅ **Hybrid architecture** (Autoencoder + CNN + BiGRU + Attention)
- ✅ **Metaheuristic feature selection** (EHO)
- ✅ **SMOTE for balancing**
- ✅ **Attention for rare class focus**

---

## 🎯 **Paper 2: EWAD-IIoT (2024/2025)**

**Title**: "A Robust Anomaly Detector for Imbalanced IIoT Data"

### **Architecture Design:**

**Components:**
1. **Ensemble of WGAN-GP Models**
   - Multiple WGAN-GP generators trained on different data subsets
   - Each WGAN generates synthetic minority samples
   - Ensemble reduces mode collapse and improves diversity

2. **Classification Model**
   - Uses generated + real data for training
   - Standard classifier (not specified, likely deep learning)

**Key Innovation:**
- **WGAN-GP (Wasserstein GAN with Gradient Penalty)**
  - Better than standard GAN for generating realistic samples
  - Gradient penalty stabilizes training
  - Generates high-quality synthetic minority samples

### **Class Imbalance Handling:**

1. **Two-Stage Approach:**
   - **Stage 1**: SMOTE oversampling (standard approach)
   - **Stage 2**: WGAN-GP generation (advanced approach)
   - **Combination**: SMOTE + WGAN-GP ensemble

2. **Ensemble Strategy:**
   - Multiple WGANs trained on different subsets
   - Reduces overfitting to specific patterns
   - Improves diversity of generated samples

### **Preprocessing Pipeline:**

1. **Z-score Filtering**
   - Removes outliers using Z-score threshold
   - Filters noisy samples that may confuse model

2. **Missing Value Imputation**
   - **KNN Imputation**: Uses k-nearest neighbors to fill missing values
   - **Statistical Imputation**: Mean/median for simple cases

3. **Min-Max Scaling**
   - Normalizes features to [0, 1] range
   - Different from z-score (preserves distribution shape)

4. **SMOTE Oversampling**
   - Applied before WGAN training

5. **WGAN-GP Generation**
   - Generates additional synthetic samples
   - Focuses on minority classes

### **Results:**
- **Recall**: ~94.7%
- **Precision**: ~93.6%
- **F1-Score**: High
- **G-Mean**: High (important for imbalanced data)
- **Dataset**: SECOM, Edge-IIoTset

### **Key Takeaways:**
- ✅ **WGAN-GP for extreme imbalance** (better than SMOTE alone)
- ✅ **Ensemble approach** (multiple generators)
- ✅ **Comprehensive preprocessing** (outlier removal, imputation)
- ✅ **Two-stage oversampling** (SMOTE + GAN)

---

## 🎯 **Paper 3: MIX_LSTM (2024)**

**Title**: "An Effective Method for Anomaly Detection in Industrial Internet of Things using XGBoost and LSTM"

### **Architecture Design:**

**Components:**
1. **XGBoost Feature Selection**
   - Computes feature importance scores
   - Selects features above threshold
   - Reduces dimensionality and noise

2. **LSTM Model**
   - Standard LSTM (not BiLSTM)
   - Captures temporal patterns in network traffic
   - Processes sequences of selected features

**Key Innovation:**
- **Optimized Loss Function**
  - Class-weighted loss function
  - Explicitly handles class imbalance
  - Penalizes misclassification of minority classes more

### **Class Imbalance Handling:**

1. **Class-Weighted Loss Function**
   - Weights computed from class distribution
   - Minority classes get higher weights
   - Formula: `weight_i = total_samples / (num_classes * class_i_count)`

2. **Feature Selection**
   - XGBoost removes noisy/irrelevant features
   - Helps model focus on discriminative features
   - Reduces overfitting to majority class patterns

### **Preprocessing Pipeline:**

1. **XGBoost Feature Selection**
   - Train XGBoost on full dataset
   - Extract feature importance scores
   - Select features above threshold
   - Use selected features for LSTM training

2. **Standard Scaling** (implied)
   - Features normalized before LSTM

### **Results:**
- **AUC-ROC**: 0.984-0.988
- **AUC-PR**: 0.988
- **FAR (False Alarm Rate)**: ~0.084 (8.4%)
- **Dataset**: UNSW-NB15, NSL-KDD

### **Key Takeaways:**
- ✅ **XGBoost for feature selection** (tree-based importance)
- ✅ **Class-weighted loss** (explicit imbalance handling)
- ✅ **LSTM for temporal patterns** (sequential modeling)
- ✅ **Simple but effective** (less complex than hybrid architectures)

---

## 🎯 **Paper 4: Adaptive Detection (2024/2025)**

**Title**: "Adaptive Cyber-Attack Detection in IIoT Using Attention-Based LSTM-CNN Models"

### **Architecture Design:**

**Components:**
1. **LSTM-CNN Hybrid**
   - **LSTM**: Captures temporal dependencies
   - **CNN**: Extracts spatial/pattern features
   - **Combination**: Both features combined

2. **Attention Mechanism**
   - **Self-Attention**: Focuses on important time steps
   - **Feature Attention**: Highlights important features
   - **Temporal Attention**: Emphasizes critical moments in sequence

**Key Innovation:**
- **Multi-level Attention**
  - Attention at different levels (feature, temporal, spatial)
  - Helps model focus on attack indicators
  - Particularly useful for rare attacks

### **Class Imbalance Handling:**

1. **SMOTE Oversampling**
   - Applied to minority classes
   - Standard SMOTE (not ADASYN)

2. **Attention-Based Focus**
   - Attention mechanism helps model focus on rare attack patterns
   - Reduces impact of majority class dominance

### **Preprocessing Pipeline:**

1. **Standard Preprocessing**
   - Normalization
   - Feature scaling

2. **SMOTE**
   - Balances classes before training

### **Results:**
- **Accuracy**: ~99%
- **Binary Classification**: 99%+
- **Multiclass Classification**: 99%+
- **Dataset**: Edge-IIoTset

### **Key Takeaways:**
- ✅ **LSTM-CNN hybrid** (temporal + spatial)
- ✅ **Multi-level attention** (feature, temporal, spatial)
- ✅ **SMOTE for balancing**
- ✅ **High performance** (99%+ accuracy)

---

## 🎯 **Paper 5: Improved Intrusion Detection (2024)**

**Title**: "An Improved Intrusion Detection Method for IIoT using Attention Mechanisms, BiGRU, and Inception-CNN"

### **Architecture Design:**

**Components:**
1. **Inception-CNN**
   - Multiple kernel sizes (1x1, 3x3, 5x5)
   - Captures patterns at different scales
   - More expressive than standard CNN

2. **BiGRU**
   - Bidirectional GRU for temporal modeling
   - Captures both forward and backward dependencies

3. **Attention Mechanism**
   - Focuses on important features and time steps
   - Helps with rare attack detection

### **Class Imbalance Handling:**

**ARL Hybrid Sampling Method:**
1. **ADASYN** (Oversampling)
   - Adaptive Synthetic Sampling
   - Generates more samples near decision boundary
   - Better than SMOTE for difficult cases

2. **RENN** (Repeated Edited Nearest Neighbors)
   - Undersamples majority class
   - Removes noisy majority samples
   - Keeps only informative majority samples

3. **LOF** (Local Outlier Factor)
   - Filters noisy samples
   - Removes outliers that may confuse model
   - Applied to both classes

**Key Innovation:**
- **Three-stage hybrid sampling** (ADASYN + RENN + LOF)
- More sophisticated than simple SMOTE
- Handles both oversampling and undersampling intelligently

### **Preprocessing Pipeline:**

1. **ARL Sampling**
   - ADASYN: Oversample minority
   - RENN: Undersample majority (intelligently)
   - LOF: Remove outliers

2. **Feature Engineering**
   - Standard normalization

### **Results:**
- **High accuracy** (not specified, but implied high)
- **Better than baseline methods**
- **Dataset**: Edge-IIoTset, UNSW-NB15

### **Key Takeaways:**
- ✅ **Hybrid sampling** (ADASYN + RENN + LOF)
- ✅ **Inception-CNN** (multi-scale patterns)
- ✅ **BiGRU + Attention** (temporal + focus)
- ✅ **Noise filtering** (LOF removes outliers)

---

## 🎯 **Paper 6: Fed-FeRe (2024/2025)**

**Title**: "Federated Feature Reduction with GRU for IIoT Intrusion Detection"

### **Architecture Design:**

**Components:**
1. **χ²-based Feature Selection**
   - Statistical feature selection
   - Selects features with high correlation to target
   - Reduces dimensionality

2. **GRU Model**
   - Simpler than LSTM (fewer parameters)
   - Still captures temporal patterns
   - More efficient for federated learning

**Key Innovation:**
- **Federated Feature Selection**
  - Feature selection done in federated setting
  - Reduces communication overhead
  - Handles non-IID data distributions

### **Class Imbalance Handling:**

1. **Class-Weighted Loss**
   - Weights computed per client
   - Each client has different class distribution
   - Adapts to client-specific imbalance

2. **Feature Selection**
   - Removes noisy features
   - Helps focus on discriminative features

### **Federated Learning Specific:**

1. **Non-IID Handling**
   - Handles different class distributions per client
   - Handles different sample sizes per client
   - Uses FedAVG with adaptations

2. **Communication Efficiency**
   - Feature selection reduces model size
   - GRU is lighter than LSTM
   - Reduces communication rounds needed

### **Results:**
- **Improved accuracy** over baseline
- **Lower false positives**
- **Better non-IID handling**

### **Key Takeaways:**
- ✅ **Federated feature selection** (χ²-based)
- ✅ **GRU for efficiency** (lighter than LSTM)
- ✅ **Client-specific class weights** (adapts to imbalance)
- ✅ **Non-IID robust** (handles distribution differences)

---

## 🎯 **Paper 7: AMCNN-LSTM (2020)**

**Title**: "Federated Learning with Attention Mechanism CNN-LSTM for IIoT Intrusion Detection"

### **Architecture Design:**

**Components:**
1. **CNN-LSTM Hybrid**
   - **CNN**: Extracts spatial patterns
   - **LSTM**: Models temporal sequences
   - **Combination**: Spatial + temporal features

2. **Attention Mechanism**
   - Focuses on important features
   - Helps with rare attack detection

### **Federated Learning Specific:**

**Gradient Compression:**
- **Top-k Selection**: Only send top-k gradients
- **Reduces communication**: 90%+ reduction in data sent
- **Maintains performance**: Minimal accuracy loss

**Key Innovation:**
- **Communication-efficient FL**
  - Gradient compression reduces overhead
  - Top-k selection preserves important updates
  - Enables more frequent updates

### **Class Imbalance Handling:**

1. **Attention Mechanism**
   - Helps focus on rare attacks
   - Reduces impact of majority class

2. **Hybrid Architecture**
   - CNN + LSTM captures complex patterns
   - Better discrimination for rare classes

### **Results:**
- **High accuracy** (not specified)
- **Reduced communication** (90%+ reduction)
- **Maintained performance** (minimal loss)

### **Key Takeaways:**
- ✅ **CNN-LSTM hybrid** (spatial + temporal)
- ✅ **Attention mechanism** (focus on important)
- ✅ **Gradient compression** (communication efficiency)
- ✅ **Federated learning optimized**

---

## 📊 **Comparative Analysis: Common Patterns**

### **1. Architecture Patterns**

| Pattern | Papers Using It | Frequency |
|---------|----------------|-----------|
| **CNN + RNN Hybrid** | SAINT-IIoT, Adaptive Detection, AMCNN-LSTM | **Very Common** |
| **Attention Mechanisms** | SAINT-IIoT, Adaptive Detection, Improved Detection | **Very Common** |
| **Autoencoder Preprocessing** | SAINT-IIoT | **Less Common** |
| **LSTM/BiGRU** | MIX_LSTM, Adaptive Detection, Improved Detection | **Very Common** |
| **Simple Models (GRU)** | Fed-FeRe | **Less Common** |

**Insight:**
- **Hybrid architectures** (CNN + RNN) are standard
- **Attention** is almost universal
- **Temporal modeling** (LSTM/BiGRU) is essential

### **2. Class Imbalance Handling Patterns**

| Method | Papers Using It | Frequency |
|--------|----------------|-----------|
| **SMOTE** | SAINT-IIoT, EWAD-IIoT, Adaptive Detection | **Very Common** |
| **ADASYN** | Improved Detection | **Less Common** |
| **WGAN-GP** | EWAD-IIoT | **Advanced** |
| **Class-Weighted Loss** | MIX_LSTM, Fed-FeRe | **Common** |
| **Hybrid Sampling** | Improved Detection (ARL) | **Advanced** |
| **Attention-Based Focus** | SAINT-IIoT, Adaptive Detection | **Common** |

**Insight:**
- **SMOTE is standard** (most papers use it)
- **WGAN-GP is advanced** (for extreme imbalance)
- **Class-weighted loss is common** (explicit handling)
- **Attention helps** (focuses on rare classes)

### **3. Feature Selection Patterns**

| Method | Papers Using It | Frequency |
|--------|----------------|-----------|
| **XGBoost Importance** | MIX_LSTM | **Common** |
| **Metaheuristic (EHO)** | SAINT-IIoT | **Advanced** |
| **χ²-based** | Fed-FeRe | **Less Common** |
| **Autoencoder** | SAINT-IIoT | **Less Common** |

**Insight:**
- **Feature selection is important** (reduces noise)
- **XGBoost is common** (tree-based importance)
- **Metaheuristic is advanced** (optimization-based)

### **4. Preprocessing Patterns**

| Method | Papers Using It | Frequency |
|--------|----------------|-----------|
| **Z-score Filtering** | EWAD-IIoT | **Common** |
| **KNN Imputation** | EWAD-IIoT | **Common** |
| **Min-Max Scaling** | EWAD-IIoT | **Common** |
| **Standard Scaling** | Most papers | **Very Common** |
| **Outlier Removal (LOF)** | Improved Detection | **Advanced** |

**Insight:**
- **Normalization is universal** (all papers do it)
- **Noise filtering is important** (Z-score, LOF)
- **Missing value imputation** (KNN is common)

---

## 🔍 **Deep Analysis: Why These Methods Work**

### **1. Why CNN + RNN Hybrid?**

**Network Traffic Characteristics:**
- **Spatial patterns**: Features have relationships (packet size, duration, etc.)
- **Temporal patterns**: Sequences matter (attack flows over time)
- **Both needed**: CNN captures spatial, RNN captures temporal

**Why It Works:**
- CNN extracts local patterns (e.g., suspicious packet combinations)
- RNN models sequences (e.g., attack progression over time)
- Combination captures both aspects

**Current Implementation Gap:**
- ❌ **No CNN** (only simple pooling)
- ❌ **No RNN** (TCN disabled)
- ⚠️ **Missing both spatial and temporal patterns**

### **2. Why Attention Mechanisms?**

**Problem with Imbalanced Data:**
- Majority class patterns dominate
- Rare attack indicators may be subtle
- Model needs to focus on important signals

**Why Attention Works:**
- **Selective focus**: Highlights important features/time steps
- **Rare class emphasis**: Can focus on minority class indicators
- **Interpretability**: Shows what model is looking at

**Current Implementation Gap:**
- ❌ **No attention** (can't focus on important features)
- ⚠️ **Model may miss subtle attack patterns**

### **3. Why WGAN-GP for Extreme Imbalance?**

**Problem with SMOTE:**
- SMOTE interpolates between existing samples
- For very rare classes (130 samples), interpolation may not be enough
- May generate unrealistic samples

**Why WGAN-GP Works:**
- **Learns distribution**: Generates samples from learned distribution
- **More realistic**: Better quality than SMOTE interpolation
- **Handles extreme cases**: Works even with very few samples

**Current Implementation:**
- ✅ **ADASYN** (better than SMOTE)
- ❌ **No WGAN-GP** (may struggle with Worms: 130 samples)

### **4. Why Feature Selection?**

**Problem with High Dimensionality:**
- Many features may be irrelevant
- Noisy features confuse model
- Model may overfit to noise

**Why Feature Selection Works:**
- **Reduces noise**: Removes irrelevant features
- **Focuses learning**: Model learns from important features only
- **Reduces overfitting**: Fewer parameters to learn

**Current Implementation:**
- ✅ **IG + RF hybrid** (good, matches XGBoost approach)
- ✅ **Feature selection implemented**

### **5. Why Class-Weighted Loss?**

**Problem with Standard Loss:**
- Standard loss treats all classes equally
- Majority class dominates gradient
- Minority class gets less learning signal

**Why Class-Weighted Loss Works:**
- **Balances learning**: Gives more weight to minority classes
- **Explicit handling**: Directly addresses imbalance
- **Simple but effective**: Easy to implement

**Current Implementation:**
- ✅ **Focal Loss** (better than class-weighted)
- ✅ **Effective Number weighting** (advanced method)
- ✅ **Already using best practices**

---

## 📈 **Method Effectiveness Ranking**

### **For Class Imbalance (Most Effective → Least):**

1. **WGAN-GP + SMOTE** (EWAD-IIoT) - **Most Effective**
   - Handles extreme imbalance (130 samples)
   - Generates realistic samples
   - Ensemble approach

2. **ARL Hybrid Sampling** (Improved Detection) - **Very Effective**
   - ADASYN + RENN + LOF
   - Intelligent oversampling + undersampling
   - Noise filtering

3. **ADASYN** (Current Implementation) - **Effective**
   - Better than SMOTE
   - Adaptive to difficulty

4. **SMOTE** (Most Papers) - **Standard**
   - Widely used
   - Simple and effective

5. **Class-Weighted Loss** (MIX_LSTM) - **Supporting Method**
   - Helps but not sufficient alone
   - Needs to be combined with resampling

### **For Architecture (Most Effective → Least):**

1. **CNN-BiGRU-Attention** (SAINT-IIoT) - **Most Effective**
   - Captures spatial + temporal + focus
   - 99%+ accuracy

2. **LSTM-CNN-Attention** (Adaptive Detection) - **Very Effective**
   - Temporal + spatial + focus
   - 99%+ accuracy

3. **Inception-CNN-BiGRU-Attention** (Improved Detection) - **Very Effective**
   - Multi-scale + temporal + focus
   - High accuracy

4. **LSTM** (MIX_LSTM) - **Effective**
   - Temporal modeling
   - 98%+ AUC

5. **Simple Pooling** (Current) - **Basic**
   - No temporal patterns
   - Limited expressiveness

---

## 🎯 **Key Insights from Literature Study**

### **1. Architecture is Critical**

**Finding:**
- Papers achieving **99%+ accuracy** all use **hybrid architectures**
- **CNN + RNN + Attention** is the standard
- **Simple architectures** (like current pooling) achieve lower performance

**Implication:**
- Current simple pooling is a **major limitation**
- Need **temporal modeling** (LSTM/BiGRU/TCN)
- Need **attention** for rare class focus

### **2. Oversampling Strategy Matters**

**Finding:**
- **SMOTE is standard** but **WGAN-GP is better** for extreme cases
- **Hybrid sampling** (oversample + undersample) is effective
- **Noise filtering** (LOF) helps

**Implication:**
- Current **ADASYN is good** (better than SMOTE)
- But may need **WGAN-GP** for extreme minority (Worms: 130)
- Consider **hybrid sampling** (ARL method)

### **3. Feature Selection is Important**

**Finding:**
- All high-performing papers use **feature selection**
- **XGBoost importance** is common
- **Metaheuristic optimization** (EHO) is advanced

**Implication:**
- Current **IG + RF hybrid** is good
- Matches XGBoost approach
- Could consider **metaheuristic** for optimization

### **4. Loss Function Design**

**Finding:**
- **Class-weighted loss** is common
- **Focal Loss** is also used
- **Effective Number weighting** (current) is advanced

**Implication:**
- Current **Focal Loss + Effective Number** is **better than most papers**
- This is a **strength** of current implementation

### **5. Preprocessing Quality**

**Finding:**
- **Comprehensive preprocessing** is essential
- **Noise filtering** (Z-score, LOF) helps
- **Missing value imputation** (KNN) is common

**Implication:**
- Current preprocessing is **good** (7-step pipeline)
- Could add **more noise filtering** (LOF)
- Could add **better imputation** (KNN)

---

## 📋 **Summary: What High-Quality Papers Do**

### **Universal Patterns (All Papers):**

1. ✅ **Temporal Modeling** (LSTM/BiGRU/TCN)
2. ✅ **Attention Mechanisms** (focus on important)
3. ✅ **Oversampling** (SMOTE/ADASYN/WGAN-GP)
4. ✅ **Feature Selection** (XGBoost/EHO/χ²)
5. ✅ **Class-Weighted Loss** (explicit imbalance handling)
6. ✅ **Comprehensive Preprocessing** (normalization, noise filtering)

### **Advanced Patterns (Top Papers):**

1. ✅ **Hybrid Architectures** (CNN + RNN + Attention)
2. ✅ **WGAN-GP** (for extreme imbalance)
3. ✅ **Hybrid Sampling** (oversample + undersample + filter)
4. ✅ **Autoencoder Preprocessing** (deep feature learning)
5. ✅ **Ensemble Methods** (multiple models)

### **Current Implementation Status:**

| Method | Current Status | Literature Standard |
|--------|---------------|-------------------|
| **Temporal Modeling** | ❌ **Missing** | ✅ **Required** |
| **Attention** | ❌ **Missing** | ✅ **Required** |
| **Oversampling** | ✅ **ADASYN** | ✅ **SMOTE/ADASYN** |
| **Feature Selection** | ✅ **IG+RF** | ✅ **XGBoost/EHO** |
| **Loss Function** | ✅ **Focal+Effective** | ✅ **Class-weighted** |
| **Preprocessing** | ✅ **7-step** | ✅ **Comprehensive** |
| **Architecture** | ❌ **Simple** | ✅ **Hybrid** |
| **WGAN-GP** | ❌ **Missing** | ⚠️ **Advanced** |

---

## 💡 **Key Findings**

### **What Current Implementation Does Well:**
1. ✅ **Loss function** (Focal Loss + Effective Number) - **Better than most papers**
2. ✅ **Preprocessing** (7-step pipeline) - **Comprehensive**
3. ✅ **Oversampling** (ADASYN) - **Better than SMOTE**
4. ✅ **Feature selection** (IG+RF) - **Matches XGBoost approach**

### **Critical Gaps:**
1. 🚨 **No temporal modeling** (LSTM/BiGRU/TCN) - **CRITICAL**
2. 🚨 **No attention mechanisms** - **CRITICAL**
3. 🚨 **Simple architecture** (pooling only) - **CRITICAL**
4. ⚠️ **No WGAN-GP** (for extreme minority) - **HIGH**

### **Why Performance Gap Exists:**
- **Literature**: 99%+ accuracy with hybrid architectures
- **Current**: 56.34% accuracy with simple pooling
- **Gap**: **-42.66%** - Architecture is the primary limitation

---

**Last Updated**: 2026-01-20  
**Focus**: Deep study of methods from high-quality papers  
**Status**: Comprehensive analysis complete

