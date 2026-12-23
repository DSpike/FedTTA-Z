# Overall System Robustness Improvement Plan

## 🚨 **Current Performance Assessment**

### **Current Metrics (Latest Configuration - Reverted Config with 15 rounds)**

| Metric | Base Model | TTT Model | Target (SOTA) | Gap |
|--------|-----------|-----------|---------------|-----|
| **Overall Accuracy** | ~64.38% | ~67.12% | 85-90%+ | **-20-25%** ❌ |
| **Overall Recall** | 63.6% | 70%+ | 80-90%+ | **-10-20%** ⚠️ |
| **Overall F1-Score** | 0.667 | 0.72 | 0.85-0.90+ | **-0.13-0.18** ❌ |
| **ROC-AUC** | 0.711 | 0.790 | 0.90-0.95+ | **-0.10-0.15** ⚠️ |
| **AUC-PR** | 0.667-0.676 | 0.839 | 0.85-0.90+ | **-0.01-0.05** ⚠️ |
| **Zero-Day Detection** | 92.28% | 95.20% | 85-90%+ | **✅ EXCELLENT** |

### **Key Issues Identified**

1. ❌ **Overall Accuracy is Low (64-67%)**: Well below SOTA standards (85-90%)
2. ❌ **Overall Recall is Moderate (63-70%)**: Missing 30-37% of attacks
3. ⚠️ **Overall F1-Score is Moderate (0.67-0.72)**: Below SOTA (0.85-0.90)
4. ✅ **Zero-Day Detection is Excellent (92-95%)**: This is your strength!
5. ⚠️ **Known Attack Detection is Lower**: Model struggles more with known attacks than zero-day

### **The Paradox: Why Zero-Day Works Better Than Known Attacks?**

**Current Observation**:
- Zero-Day Detection: **92-95%** ✅ (Excellent)
- Known Attack Detection: **~63-70%** ⚠️ (Moderate)

**Possible Explanations**:
1. **Sample Size Effect**: Only 583 zero-day samples vs 28,816 known attacks
   - Small sample size can inflate performance (less variance)
   - Known attacks have more diverse patterns (harder to detect)

2. **Class Imbalance**: Known attacks have severe imbalance across attack types
   - Some attack types are much rarer than others
   - Model may perform well on common attacks but poorly on rare ones

3. **Embedding Quality**: Embeddings may separate zero-day attacks better
   - Zero-day attacks may be more distinct from normal traffic
   - Known attacks may overlap more with normal patterns

4. **Prototype Quality**: Prototypes computed from known attacks may not represent all attack types well
   - Some attack types underrepresented in support set
   - Zero-day attacks might be more similar to "attack" prototype than diverse known attacks

---

## 🎯 **Root Cause Analysis**

### **1. Embedding Quality Issues**

**Evidence**:
- Only **63% of attack samples** are closer to Attack prototype (should be >80%)
- Only **76% of normal samples** are closer to Normal prototype (should be >90%)
- **Distance-based classification accuracy**: ~65-70% (should be >85%)

**Impact**: Poor embedding separation → Poor overall classification → Low accuracy/recall

### **2. Prototype Representation Issues**

**Evidence**:
- Support set: 300 Normal + 300 Attack (known attacks only)
- **Problem**: Known attacks are diverse (9 different types)
- **300 attack samples** may not represent all attack types well
- Some attack types underrepresented → Poor prototype quality

### **3. Class Imbalance in Known Attacks**

**Evidence**:
- Training data has severe imbalance (430.8:1 for some attack types)
- Some attack types have very few samples
- Model learns common patterns but misses rare patterns

### **4. Insufficient Training**

**Current Settings**:
- **15 rounds** of federated learning
- **20 meta-epochs** (quick test setting)
- **50 meta-tasks** (quick test setting)
- **50 TTT steps** (quick test setting)

**Impact**: Model may be undertrained for robust overall performance

---

## 🔧 **Action Plan: Improve Overall System Robustness**

### **Phase 1: Improve Embedding Quality (HIGH PRIORITY)** ⭐⭐⭐

#### **1.1 Increase Contrastive Learning Strength**

**Current**: `contrastive_loss_weight = 1.0`, `contrastive_margin = 2.0`

**Problem**: May not be strong enough to separate all attack types

**Solutions**:

**Option A: Gradually Increase Contrastive Loss Weight**
```python
# In config.py
contrastive_loss_weight: float = 1.2  # Increase from 1.0 to 1.2 (gradual)
contrastive_margin: float = 2.2       # Increase from 2.0 to 2.2 (gradual)
```
- **Risk**: Low (gradual increase, can revert)
- **Expected Improvement**: +5-10% embedding separation
- **Test**: Run with 15 rounds, monitor embedding quality

**Option B: Adaptive Contrastive Loss**
```python
# Increase contrastive loss weight over rounds
contrastive_loss_weight = 1.0 + (round_number / num_rounds) * 0.5  # 1.0 → 1.5
```
- **Risk**: Medium (more complex)
- **Expected Improvement**: +10-15% embedding separation
- **Benefit**: Stronger separation as training progresses

**Recommendation**: **Start with Option A** (simpler, lower risk)

#### **1.2 Improve Support Set Quality**

**Current**: 300 Normal + 300 Attack (random or balanced)

**Problem**: May not represent all attack types

**Solution**: **Stratified Support Set Selection**
```python
# Select support samples to represent all attack types
# Ensure each attack type is represented proportionally
support_samples_per_attack_type = {
    'Fuzzers': 50,
    'Analysis': 30,
    'DoS': 40,
    'Exploits': 60,
    'Generic': 70,
    # ... etc
}
```
- **Expected Improvement**: +5-10% overall recall
- **Benefit**: Better prototype representation

#### **1.3 Add Embedding Regularization**

**Solution**: Add triplet loss or center loss
```python
# Triplet loss: Pull similar samples closer, push dissimilar further
triplet_loss_weight: float = 0.3
```
- **Expected Improvement**: +5-10% embedding quality
- **Risk**: Medium (additional hyperparameter)

---

### **Phase 2: Improve Prototype Computation (HIGH PRIORITY)** ⭐⭐⭐

#### **2.1 Weighted Prototype Computation**

**Current**: Simple mean of support embeddings

**Problem**: All samples weighted equally, but some attack types are more important

**Solution**: **Weighted Mean Based on Attack Type Frequency**
```python
# Weight prototypes by attack type importance
attack_type_weights = {
    'Fuzzers': 1.2,      # Common, important
    'DoS': 1.5,          # Critical for IIoT
    'Exploits': 1.3,     # High severity
    # ... etc
}
weighted_prototype = sum(weight[i] * embedding[i] for i in support_set) / sum(weights)
```
- **Expected Improvement**: +3-7% overall recall
- **Benefit**: Better representation of important attack types

#### **2.2 Multi-Prototype Representation**

**Current**: Single prototype per class (Normal, Attack)

**Problem**: Attacks are diverse - single prototype may not represent all types

**Solution**: **Multiple Prototypes per Class (Clustering)**
```python
# Cluster attack samples into k clusters (e.g., k=5)
# Compute prototype for each cluster
# Classify based on distance to nearest prototype
num_attack_prototypes: int = 5  # Multiple prototypes for attacks
num_normal_prototypes: int = 2  # Maybe 2 for normal (different traffic types)
```
- **Expected Improvement**: +10-15% overall recall
- **Benefit**: Better representation of diverse attack types
- **Risk**: Higher (more complex, more parameters)

**Recommendation**: **Try this if Phase 1 doesn't improve enough**

---

### **Phase 3: Address Class Imbalance (MEDIUM PRIORITY)** ⭐⭐

#### **3.1 Focal Loss for Class Imbalance**

**Current**: Using focal loss (alpha=0.332, gamma=1.5)

**Problem**: May need adjustment for severe imbalance

**Solution**: **Increase Focal Loss Strength**
```python
# In config.py
focal_alpha: float = 0.4  # Increase from 0.332 to 0.4 (favor rare classes more)
focal_gamma: float = 2.0  # Increase from 1.5 to 2.0 (focus on hard examples)
```
- **Expected Improvement**: +3-7% recall for rare attack types
- **Risk**: Low (focal loss already in use)

#### **3.2 Oversampling Rare Attack Types**

**Solution**: Oversample rare attack types in support set
```python
# Ensure rare attack types have minimum representation in support set
min_samples_per_attack_type: int = 20  # Minimum samples per attack type
```
- **Expected Improvement**: +2-5% recall for rare attacks

#### **3.3 Class-Weighted Loss**

**Solution**: Weight loss by inverse class frequency
```python
class_weights = {
    'Normal': 1.0,
    'Fuzzers': 2.0,        # Common
    'DoS': 3.0,            # Critical, less common
    'Worms': 5.0,          # Very rare
    # ... etc
}
```
- **Expected Improvement**: +5-10% recall for rare attacks
- **Risk**: Medium (may overfit to rare classes)

---

### **Phase 4: Increase Training Intensity (MEDIUM PRIORITY)** ⭐⭐

#### **4.1 Increase Federated Learning Rounds**

**Current**: 15 rounds

**Problem**: May need more rounds for convergence

**Solution**: **Gradually Increase Rounds**
```python
# Test: 20, 25, 30 rounds
num_rounds: int = 20  # Start with 20 (not too aggressive)
```
- **Expected Improvement**: +2-5% overall performance
- **Risk**: Low (can test incrementally)
- **Trade-off**: More communication cost

#### **4.2 Increase Meta-Learning Intensity**

**Current**: 20 meta-epochs, 50 meta-tasks

**Problem**: May be undertrained

**Solution**: **Increase Meta-Training**
```python
meta_epochs: int = 30      # Increase from 20 to 30 (gradual)
num_meta_tasks: int = 75   # Increase from 50 to 75 (gradual)
```
- **Expected Improvement**: +3-7% overall performance
- **Risk**: Low (gradual increase)
- **Trade-off**: More training time

#### **4.3 Increase TTT Adaptation Steps**

**Current**: 50 TTT steps

**Problem**: May not adapt enough

**Solution**: **Increase TTT Steps**
```python
ttt_base_steps: int = 75   # Increase from 50 to 75 (gradual)
```
- **Expected Improvement**: +2-5% TTT performance
- **Risk**: Low (gradual increase)
- **Trade-off**: More inference time

**Recommendation**: **Increase gradually**, don't jump to full training settings immediately

---

### **Phase 5: Improve Threshold Selection (LOW PRIORITY)** ⭐

#### **5.1 Optimize Classification Threshold**

**Current**: Using distance-based threshold (argmin)

**Problem**: May not be optimal for all attack types

**Solution**: **Attack-Type-Specific Thresholds**
```python
# Different thresholds for different attack types
attack_type_thresholds = {
    'DoS': 0.3,        # Lower threshold (more sensitive)
    'Exploits': 0.4,   # Medium threshold
    'Worms': 0.2,      # Very low threshold (rare but critical)
}
```
- **Expected Improvement**: +2-5% overall recall
- **Risk**: Low (doesn't affect training)

#### **5.2 Adaptive Threshold Based on Sample Uncertainty**

**Solution**: Lower threshold for uncertain samples
```python
# Use entropy or distance ratio to measure uncertainty
uncertainty_threshold = 0.3  # Lower threshold for uncertain samples
```
- **Expected Improvement**: +1-3% recall
- **Risk**: Low

---

## 📊 **Prioritized Implementation Plan**

### **Week 1: Quick Wins (Low Risk, High Impact)**

1. ✅ **Increase Contrastive Loss Weight**: 1.0 → 1.2
2. ✅ **Increase Contrastive Margin**: 2.0 → 2.2
3. ✅ **Optimize Focal Loss**: alpha 0.332 → 0.4, gamma 1.5 → 2.0
4. ✅ **Test with 20 rounds** (instead of 15)

**Expected Improvement**: +5-10% overall accuracy, +5-10% recall

### **Week 2: Embedding Quality (Medium Risk, High Impact)**

1. ✅ **Implement Stratified Support Set Selection**
2. ✅ **Test Multi-Prototype Representation** (k=3 for attacks)
3. ✅ **Increase Meta-Training**: 20 → 30 epochs, 50 → 75 tasks

**Expected Improvement**: +10-15% overall accuracy, +10-15% recall

### **Week 3: Advanced Techniques (Higher Risk, High Potential)**

1. ✅ **Implement Weighted Prototype Computation**
2. ✅ **Increase TTT Steps**: 50 → 75
3. ✅ **Test Adaptive Contrastive Loss**

**Expected Improvement**: +5-10% additional improvement

---

## 🎯 **Success Criteria**

### **Short-Term Goals (1-2 weeks)**

| Metric | Current | Target | Gap |
|--------|---------|--------|-----|
| **Overall Accuracy** | 64-67% | 75-80% | -8-13% |
| **Overall Recall** | 63-70% | 75-80% | -5-12% |
| **Overall F1-Score** | 0.67-0.72 | 0.75-0.80 | -0.03-0.08 |
| **ROC-AUC** | 0.71-0.79 | 0.80-0.85 | -0.01-0.09 |

### **Medium-Term Goals (2-4 weeks)**

| Metric | Current | Target | Gap |
|--------|---------|--------|-----|
| **Overall Accuracy** | 64-67% | 80-85% | -13-18% |
| **Overall Recall** | 63-70% | 80-85% | -10-17% |
| **Overall F1-Score** | 0.67-0.72 | 0.80-0.85 | -0.08-0.13 |
| **ROC-AUC** | 0.71-0.79 | 0.85-0.90 | -0.06-0.14 |

### **Long-Term Goals (SOTA Competitive)**

| Metric | Current | Target | Gap |
|--------|---------|--------|-----|
| **Overall Accuracy** | 64-67% | 85-90%+ | -18-23% |
| **Overall Recall** | 63-70% | 85-90%+ | -15-22% |
| **Overall F1-Score** | 0.67-0.72 | 0.85-0.90+ | -0.13-0.18 |
| **ROC-AUC** | 0.71-0.79 | 0.90-0.95+ | -0.11-0.19 |

---

## ⚠️ **Risk Management**

### **Potential Risks**

1. **Overfitting**: Increasing training too much may overfit to training distribution
   - **Mitigation**: Use validation set monitoring, early stopping

2. **Decreased Zero-Day Performance**: Improving known attacks may hurt zero-day
   - **Mitigation**: Monitor both metrics, balance improvements

3. **Increased Training Time**: More training = more time/resources
   - **Mitigation**: Incremental improvements, test with quick settings first

4. **Hyperparameter Sensitivity**: Many new parameters to tune
   - **Mitigation**: Start with conservative values, increment gradually

---

## 📝 **Implementation Checklist**

### **Phase 1: Quick Wins**
- [ ] Update `contrastive_loss_weight`: 1.0 → 1.2
- [ ] Update `contrastive_margin`: 2.0 → 2.2
- [ ] Update `focal_alpha`: 0.332 → 0.4
- [ ] Update `focal_gamma`: 1.5 → 2.0
- [ ] Update `num_rounds`: 15 → 20
- [ ] Run test and compare results

### **Phase 2: Embedding Quality**
- [ ] Implement stratified support set selection
- [ ] Test multi-prototype representation (k=3)
- [ ] Update `meta_epochs`: 20 → 30
- [ ] Update `num_meta_tasks`: 50 → 75
- [ ] Run test and compare results

### **Phase 3: Advanced Techniques**
- [ ] Implement weighted prototype computation
- [ ] Update `ttt_base_steps`: 50 → 75
- [ ] Test adaptive contrastive loss
- [ ] Run comprehensive evaluation

---

## 🎯 **Immediate Next Steps**

### **Step 1: Quick Wins Test (Start Here!)** ⭐

**Changes to Make**:
```python
# In config.py
contrastive_loss_weight: float = 1.2  # From 1.0
contrastive_margin: float = 2.2       # From 2.0
focal_alpha: float = 0.4              # From 0.332
focal_gamma: float = 2.0              # From 1.5
num_rounds: int = 20                  # From 15
```

**Test Configuration**:
- Keep other settings the same (quick test mode)
- Run with 20 rounds
- Monitor: Overall accuracy, recall, F1-score, ROC-AUC
- **Compare**: Baseline (current) vs. New configuration

**Expected**: +5-10% improvement in overall metrics

---

## 📊 **Monitoring & Evaluation**

### **Metrics to Track**

1. **Overall Performance** (Primary):
   - Overall Accuracy
   - Overall Recall
   - Overall F1-Score
   - ROC-AUC
   - AUC-PR

2. **Zero-Day Performance** (Secondary - Don't degrade):
   - Zero-Day Detection Rate
   - Zero-Day Recall
   - Zero-Day F1-Score

3. **Embedding Quality** (Diagnostic):
   - % Attack samples closer to Attack prototype (target: >80%)
   - % Normal samples closer to Normal prototype (target: >90%)
   - Distance-based classification accuracy (target: >85%)

4. **Known Attack Performance** (Diagnostic):
   - Recall per attack type
   - Precision per attack type
   - F1-Score per attack type

---

## 🎯 **Summary**

### **Key Problem**
Overall system robustness is poor (64-67% accuracy) despite excellent zero-day detection (92-95%).

### **Root Causes**
1. **Embedding Quality**: Only 63% attack samples closer to attack prototype
2. **Prototype Representation**: Single prototype may not represent diverse attacks
3. **Class Imbalance**: Severe imbalance in known attacks
4. **Insufficient Training**: Quick test settings may be undertrained

### **Immediate Action**
**Start with Quick Wins (Phase 1)**:
1. Increase contrastive loss weight: 1.0 → 1.2
2. Increase contrastive margin: 2.0 → 2.2
3. Optimize focal loss: alpha 0.332 → 0.4, gamma 1.5 → 2.0
4. Increase rounds: 15 → 20

**Expected Improvement**: +5-10% overall accuracy/recall

### **Long-Term Strategy**
1. Improve embedding quality (multi-prototype, weighted prototypes)
2. Address class imbalance (oversampling, class-weighted loss)
3. Increase training intensity (gradually, monitor for overfitting)
4. Optimize threshold selection (attack-type-specific thresholds)

---

**Document Created**: 2025-01-21  
**Status**: Action Plan Ready for Implementation

