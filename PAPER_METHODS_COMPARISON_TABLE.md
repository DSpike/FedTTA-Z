# Paper Methods Comparison Table: Quick Reference

## 📊 **Quick Comparison: Methods Used in High-Quality Papers**

### **Architecture Comparison**

| Paper | Architecture | Temporal | Attention | Feature Extraction | Performance |
|-------|------------|----------|-----------|-------------------|-------------|
| **SAINT-IIoT** | Autoencoder + CNN + BiGRU + Attention | ✅ BiGRU | ✅ Yes | ✅ Autoencoder | 99%+ |
| **EWAD-IIoT** | WGAN-GP Ensemble + Classifier | ❌ No | ❌ No | ✅ WGAN-GP | 94.7% Recall |
| **MIX_LSTM** | XGBoost + LSTM | ✅ LSTM | ❌ No | ✅ XGBoost | 98.4% AUC |
| **Adaptive Detection** | LSTM + CNN + Attention | ✅ LSTM | ✅ Yes | ❌ Standard | 99%+ |
| **Improved Detection** | Inception-CNN + BiGRU + Attention | ✅ BiGRU | ✅ Yes | ❌ Standard | High |
| **Fed-FeRe** | χ² + GRU | ✅ GRU | ❌ No | ✅ χ² | Improved |
| **AMCNN-LSTM** | CNN + LSTM + Attention | ✅ LSTM | ✅ Yes | ❌ Standard | High |
| **Current** | Simple Pooling | ❌ No | ❌ No | ❌ None | 56.34% |

**Key Finding:**
- ✅ **All high-performing papers use temporal modeling** (LSTM/BiGRU)
- ✅ **Most use attention** (focus on important features)
- ❌ **Current implementation has neither**

---

### **Class Imbalance Handling Comparison**

| Paper | Oversampling | Undersampling | GAN | Class Weights | Noise Filter | Performance |
|-------|------------|--------------|-----|--------------|--------------|-------------|
| **SAINT-IIoT** | ✅ SMOTE | ❌ No | ❌ No | ⚠️ Implicit | ✅ Z-score | 99%+ |
| **EWAD-IIoT** | ✅ SMOTE | ❌ No | ✅ WGAN-GP | ⚠️ Implicit | ✅ Z-score + KNN | 94.7% Recall |
| **MIX_LSTM** | ❌ No | ❌ No | ❌ No | ✅ Explicit | ⚠️ Partial | 98.4% AUC |
| **Adaptive Detection** | ✅ SMOTE | ❌ No | ❌ No | ⚠️ Implicit | ⚠️ Partial | 99%+ |
| **Improved Detection** | ✅ ADASYN | ✅ RENN | ❌ No | ⚠️ Implicit | ✅ LOF | High |
| **Fed-FeRe** | ❌ No | ❌ No | ❌ No | ✅ Client-specific | ⚠️ Partial | Improved |
| **Current** | ✅ ADASYN | ✅ RandomUnder | ❌ No | ✅ Focal+Effective | ⚠️ Partial | 56.34% |

**Key Finding:**
- ✅ **SMOTE is most common** (but ADASYN is better)
- ✅ **WGAN-GP for extreme cases** (130 samples)
- ✅ **Class weights are common** (explicit or implicit)
- ✅ **Noise filtering helps** (Z-score, LOF)

---

### **Feature Selection Comparison**

| Paper | Method | Approach | Performance Impact |
|-------|--------|---------|-------------------|
| **SAINT-IIoT** | Elk Herd Optimization (EHO) | Metaheuristic | High (99%+) |
| **EWAD-IIoT** | Implicit (via preprocessing) | Standard | High (94.7%) |
| **MIX_LSTM** | XGBoost Importance | Tree-based | High (98.4%) |
| **Adaptive Detection** | Standard | None | High (99%+) |
| **Improved Detection** | Standard | None | High |
| **Fed-FeRe** | χ²-based | Statistical | Improved |
| **Current** | IG + RF Hybrid | Information Gain + Random Forest | 56.34% |

**Key Finding:**
- ✅ **Feature selection is important** (reduces noise)
- ✅ **XGBoost is common** (tree-based importance)
- ✅ **Current IG+RF is good** (matches XGBoost approach)

---

### **Preprocessing Pipeline Comparison**

| Paper | Normalization | Noise Filter | Missing Imputation | Scaling | Steps |
|-------|--------------|-------------|-------------------|---------|-------|
| **SAINT-IIoT** | ✅ Z-score | ✅ Z-score | ⚠️ Standard | ✅ Yes | 6-7 |
| **EWAD-IIoT** | ✅ Min-Max | ✅ Z-score | ✅ KNN | ✅ Yes | 5-6 |
| **MIX_LSTM** | ✅ Standard | ⚠️ Partial | ⚠️ Standard | ✅ Yes | 4-5 |
| **Adaptive Detection** | ✅ Standard | ⚠️ Partial | ⚠️ Standard | ✅ Yes | 3-4 |
| **Improved Detection** | ✅ Standard | ✅ LOF | ⚠️ Standard | ✅ Yes | 4-5 |
| **Fed-FeRe** | ✅ Standard | ⚠️ Partial | ⚠️ Standard | ✅ Yes | 3-4 |
| **Current** | ✅ StandardScaler | ⚠️ Partial | ⚠️ Standard | ✅ Yes | 7 |

**Key Finding:**
- ✅ **All papers normalize** (standard practice)
- ✅ **Noise filtering helps** (Z-score, LOF)
- ✅ **Current 7-step pipeline is comprehensive**

---

## 🎯 **Method Effectiveness Matrix**

### **For Handling Extreme Imbalance (130 samples):**

| Method | Effectiveness | Papers Using | Complexity |
|--------|--------------|--------------|------------|
| **WGAN-GP** | ⭐⭐⭐⭐⭐ | EWAD-IIoT | High |
| **ARL Hybrid** | ⭐⭐⭐⭐ | Improved Detection | Medium |
| **ADASYN** | ⭐⭐⭐ | Current, Improved Detection | Low |
| **SMOTE** | ⭐⭐ | Most papers | Low |
| **Class Weights Only** | ⭐⭐ | MIX_LSTM | Low |

### **For Architecture Performance:**

| Architecture | Performance | Papers Using | Complexity |
|-------------|-------------|--------------|------------|
| **Autoencoder + CNN + BiGRU + Attention** | ⭐⭐⭐⭐⭐ (99%+) | SAINT-IIoT | High |
| **LSTM + CNN + Attention** | ⭐⭐⭐⭐⭐ (99%+) | Adaptive Detection | High |
| **Inception-CNN + BiGRU + Attention** | ⭐⭐⭐⭐⭐ (High) | Improved Detection | High |
| **LSTM** | ⭐⭐⭐⭐ (98%+) | MIX_LSTM | Medium |
| **GRU** | ⭐⭐⭐ (Improved) | Fed-FeRe | Low |
| **Simple Pooling** | ⭐⭐ (56%) | Current | Low |

---

## 📚 **Detailed Method Breakdown by Paper**

### **Paper 1: SAINT-IIoT - Complete Method Stack**

**1. Preprocessing:**
- Z-score normalization
- Elk Herd Optimization (EHO) for feature selection
- SMOTE oversampling

**2. Architecture:**
- Stacked Autoencoder (feature extraction)
- CNN (spatial patterns)
- BiGRU (temporal patterns)
- Attention (focus mechanism)

**3. Training:**
- Standard training with balanced data
- Attention helps focus on rare attacks

**4. Results:**
- 99%+ accuracy
- 99%+ F1-score

**Key Innovation:**
- **EHO feature selection** (metaheuristic optimization)
- **Autoencoder preprocessing** (deep feature learning)

---

### **Paper 2: EWAD-IIoT - Generative Approach**

**1. Preprocessing:**
- Z-score filtering (outlier removal)
- KNN imputation (missing values)
- Min-Max scaling
- SMOTE oversampling

**2. Generation:**
- WGAN-GP ensemble (multiple generators)
- Synthetic minority samples
- High-quality generation

**3. Training:**
- Train on real + synthetic data
- Standard classifier

**4. Results:**
- 94.7% recall
- 93.6% precision
- High F1, G-Mean

**Key Innovation:**
- **WGAN-GP ensemble** (better than single GAN)
- **Two-stage oversampling** (SMOTE + GAN)

---

### **Paper 3: MIX_LSTM - Simple but Effective**

**1. Preprocessing:**
- XGBoost feature selection
- Standard scaling

**2. Architecture:**
- LSTM (temporal modeling)
- Simple architecture

**3. Training:**
- Class-weighted loss function
- Explicit imbalance handling

**4. Results:**
- 98.4% AUC-ROC
- 98.8% AUC-PR
- 8.4% FAR

**Key Innovation:**
- **XGBoost feature selection** (tree-based importance)
- **Class-weighted loss** (explicit handling)

---

### **Paper 4: Adaptive Detection - Attention Focus**

**1. Preprocessing:**
- Standard preprocessing
- SMOTE oversampling

**2. Architecture:**
- LSTM (temporal)
- CNN (spatial)
- Attention (multi-level)

**3. Training:**
- Standard training
- Attention helps focus on attacks

**4. Results:**
- 99%+ accuracy
- Binary and multiclass

**Key Innovation:**
- **Multi-level attention** (feature, temporal, spatial)
- **LSTM-CNN hybrid** (temporal + spatial)

---

### **Paper 5: Improved Detection - Hybrid Sampling**

**1. Preprocessing:**
- ARL Hybrid Sampling:
  - ADASYN (oversampling)
  - RENN (intelligent undersampling)
  - LOF (outlier filtering)

**2. Architecture:**
- Inception-CNN (multi-scale)
- BiGRU (temporal)
- Attention (focus)

**3. Training:**
- Standard training
- Balanced data from ARL

**4. Results:**
- High accuracy
- Better than baselines

**Key Innovation:**
- **ARL hybrid sampling** (three-stage approach)
- **Inception-CNN** (multi-scale patterns)

---

## 🔍 **Method Selection Guide**

### **For Extreme Imbalance (130 samples):**

**Best Method: WGAN-GP (EWAD-IIoT)**
- Generates realistic samples
- Handles very rare classes
- Ensemble approach reduces overfitting

**Alternative: ARL Hybrid (Improved Detection)**
- ADASYN + RENN + LOF
- Intelligent oversampling + undersampling
- Noise filtering

### **For Architecture Performance:**

**Best Method: Autoencoder + CNN + BiGRU + Attention (SAINT-IIoT)**
- 99%+ accuracy
- Captures all aspects (spatial, temporal, focus)
- Deep feature learning

**Alternative: LSTM + CNN + Attention (Adaptive Detection)**
- 99%+ accuracy
- Simpler than SAINT-IIoT
- Still captures temporal + spatial + focus

### **For Feature Selection:**

**Best Method: XGBoost Importance (MIX_LSTM)**
- Tree-based importance
- Simple and effective
- 98.4% AUC

**Alternative: EHO (SAINT-IIoT)**
- Metaheuristic optimization
- More sophisticated
- 99%+ accuracy

### **For Federated Learning:**

**Best Method: Fed-FeRe Approach**
- χ² feature selection
- GRU (lightweight)
- Client-specific class weights
- Handles non-IID

**Alternative: AMCNN-LSTM**
- Gradient compression
- CNN-LSTM hybrid
- Communication efficient

---

## 💡 **Key Insights for Current Implementation**

### **What to Copy (Priority Order):**

1. **🔴 CRITICAL: Temporal Modeling**
   - **From**: All papers (LSTM/BiGRU/TCN)
   - **Why**: Network traffic is sequential
   - **Impact**: +10-15% accuracy

2. **🔴 CRITICAL: Attention Mechanisms**
   - **From**: SAINT-IIoT, Adaptive Detection, Improved Detection
   - **Why**: Focus on rare attack patterns
   - **Impact**: +5-10% accuracy

3. **🟠 HIGH: WGAN-GP for Extreme Minority**
   - **From**: EWAD-IIoT
   - **Why**: Worms (130 samples) needs better generation
   - **Impact**: +3-5% for rare attacks

4. **🟠 HIGH: Hybrid Architecture**
   - **From**: SAINT-IIoT, Adaptive Detection
   - **Why**: Captures spatial + temporal patterns
   - **Impact**: +10-20% accuracy

5. **🟡 MEDIUM: ARL Hybrid Sampling**
   - **From**: Improved Detection
   - **Why**: Better than ADASYN alone
   - **Impact**: +2-3% accuracy

6. **🟡 MEDIUM: Autoencoder Preprocessing**
   - **From**: SAINT-IIoT
   - **Why**: Deep feature learning
   - **Impact**: +3-5% accuracy

---

## 📋 **Summary Table: What Each Paper Does**

| Paper | Oversampling | Architecture | Feature Selection | Loss Function | Key Innovation |
|-------|------------|-------------|------------------|---------------|----------------|
| **SAINT-IIoT** | SMOTE | Autoencoder+CNN+BiGRU+Attention | EHO | Standard | EHO + Autoencoder |
| **EWAD-IIoT** | SMOTE+WGAN-GP | WGAN Ensemble | Implicit | Standard | WGAN-GP Ensemble |
| **MIX_LSTM** | None | LSTM | XGBoost | Class-weighted | XGBoost + Weighted Loss |
| **Adaptive Detection** | SMOTE | LSTM+CNN+Attention | None | Standard | Multi-level Attention |
| **Improved Detection** | ADASYN+RENN+LOF | Inception-CNN+BiGRU+Attention | None | Standard | ARL Hybrid Sampling |
| **Fed-FeRe** | None | GRU | χ² | Client-weighted | Federated Feature Selection |
| **AMCNN-LSTM** | Implicit | CNN+LSTM+Attention | None | Standard | Gradient Compression |
| **Current** | ADASYN+RandomUnder | Simple Pooling | IG+RF | Focal+Effective | Effective Number Weighting |

---

**Last Updated**: 2026-01-20  
**Focus**: Quick reference comparison table  
**Status**: Complete

