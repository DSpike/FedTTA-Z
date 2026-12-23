# Evaluation Pipeline Deep Analysis

## 🔍 **Complete Evaluation Pipeline Overview**

### **Pipeline Flow:**

```
1. FEDERATED TRAINING
   ├─ Round 1, 2, ..., N
   │  ├─ Clients train locally (meta-learning)
   │  ├─ Aggregate global model (FedAVG)
   │  └─ Validate global model (validation set)
   │
2. BASE MODEL EVALUATION (After Training)
   ├─ Support Set: Training data (150 Normal + 150 Attack = 300 samples)
   ├─ Query Set: Test data (Known + Normal, excludes zero-day)
   ├─ Compute prototypes from support set
   └─ Predict query set using prototypes
   │
3. TTT ADAPTATION
   ├─ Adapt model on zero-day samples
   └─ Evaluate adapted model
   │
4. ADAPTED MODEL EVALUATION
   ├─ Support Set: Training data (150 Normal + 150 Attack = 300 samples)
   ├─ Query Set: Test data (ALL samples including zero-day)
   ├─ Compute prototypes from support set
   └─ Predict query set using prototypes
```

---

## ❌ **CRITICAL ISSUES FOUND**

### **1. VALIDATION EVALUATION ISSUE (During Training)**

**Location:** `main.py` line 3136-3147

**Current Implementation:**
```python
# Prototype-based evaluation: Create support set from validation data
val_support_size = min(100, len(X_val_tensor) // 2)
val_query_size = len(X_val_tensor) - val_support_size

# Split validation set into support/query
val_support_x = X_val_tensor[val_support_indices]  # 100 samples from VALIDATION
val_query_x = X_val_tensor[val_query_indices]      # Rest from VALIDATION
```

**Problem:**
- **Using validation data as support set** → Then evaluating on same validation data (just split)
- This is **data leakage** - model sees validation distribution during evaluation
- Prototypes computed from validation data may not generalize to test data
- **Small support set** (100 samples) may not represent class distribution well

**Impact:**
- Validation accuracy may be **inflated** (overfitting to validation distribution)
- Doesn't reflect true generalization to test set
- Prototypes from validation may not work well on test set

**Fix:**
```python
# Use TRAINING data as support set (not validation)
# This matches the base model evaluation methodology
X_train_tensor = torch.FloatTensor(self.preprocessed_data['X_train']).to(self.device)
y_train_tensor = torch.LongTensor(self.preprocessed_data['y_train']).to(self.device)
y_train_binary = (y_train_tensor != 0).long()

# Create balanced support set from training data
normal_indices = torch.where(y_train_binary == 0)[0]
attack_indices = torch.where(y_train_binary == 1)[0]
target_per_class = min(150, len(normal_indices), len(attack_indices))
normal_sample = normal_indices[torch.randperm(len(normal_indices))[:target_per_class]]
attack_sample = attack_indices[torch.randperm(len(attack_indices))[:target_per_class]]
support_indices = torch.cat([normal_sample, attack_sample])
val_support_x = X_train_tensor[support_indices]
val_support_y = y_train_binary[support_indices]

# Query set: Use validation data
val_query_x = X_val_tensor
val_query_y = y_val_tensor
```

---

### **2. BASE MODEL EVALUATION ISSUES**

**Location:** `main.py` line 4651-4726

**Current Implementation:**
```python
# Support set from training data (GOOD ✅)
support_x = X_train_tensor[support_indices]  # 150 Normal + 150 Attack = 300 samples
support_y = y_train_binary[support_indices]

# Query set: Test data (GOOD ✅)
X_test_filtered = X_test_tensor[non_zero_day_mask]  # Excludes zero-day
```

**Issues Found:**

#### **A. Support Set Quality**
- **Random selection** from training data
- May not be representative of class distribution
- No guarantee of balanced attack types

**Fix:**
- Use stratified sampling to ensure balanced attack types
- Or use all available training data (if memory allows)

#### **B. Prototype Computation**
- Simple **mean embedding** per class
- Assumes all samples in class are similar
- May not work well for heterogeneous classes (different attack types)

**Current:**
```python
prototype = support_embeddings[mask].mean(dim=0)  # Simple mean
```

**Better:**
- Weighted mean (by confidence)
- Multiple prototypes per class (k-means)
- Or use all support samples (nearest neighbor)

#### **C. Embedding Quality Dependency**
- Prototypes depend on **embedding quality**
- If embeddings aren't well-learned (due to insufficient training), prototypes are poor
- **Only 1 round** (now fixed to 10) was causing this

---

### **3. EVALUATION METHODOLOGY MISMATCH**

**Training:**
- Uses **meta-learning tasks** (few-shot support/query splits)
- Trains on **100 meta-tasks** per client
- Optimizes for **few-shot task performance**

**Evaluation:**
- Uses **prototype-based evaluation**
- Single support set from training data
- Predicts based on **distance to prototypes**

**Problem:**
- Model trained for **few-shot task adaptation**
- But evaluated using **prototype-based inference**
- These are **different methodologies**!

**Impact:**
- Model may perform well on meta-tasks (80% accuracy)
- But poorly on prototype-based evaluation (47.6% accuracy)
- **Methodology mismatch** causes performance gap

**Solution Options:**

**Option A: Match Training to Evaluation**
- Train using prototype-based loss (not meta-learning tasks)
- Use same prototype-based evaluation during training

**Option B: Match Evaluation to Training**
- Evaluate using meta-learning tasks (not prototype-based)
- Create meta-tasks from test set and evaluate

**Option C: Hybrid**
- Use both during training
- Evaluate using prototype-based (standard for few-shot learning)

---

### **4. SUPPORT SET SIZE ISSUES**

**Current Sizes:**
- **Validation**: 100 samples (50% of validation set)
- **Base Model**: 300 samples (150 per class)
- **Round Accuracy**: 50 samples (very small!)

**Problems:**
- **Too small** support sets → unstable prototypes
- **Random selection** → may not be representative
- **No stratification** → may miss important attack types

**Impact:**
- Prototypes computed from small/unrepresentative support sets
- Test samples may not match support set distribution
- Poor predictions → low accuracy

**Fix:**
- Increase support set sizes (300+ samples)
- Use stratified sampling (ensure all attack types represented)
- Or use all available training data (if memory allows)

---

### **5. PROTOTYPE QUALITY ISSUES**

**How Prototypes Are Computed:**
```python
# Extract embeddings
support_embeddings = model.extract_embeddings(support_x)  # (N, embedding_dim)

# Compute prototypes as mean per class
for label in unique_labels:
    mask = (support_y == label)
    prototype = support_embeddings[mask].mean(dim=0)  # Simple mean
```

**Issues:**

#### **A. Simple Mean Assumption**
- Assumes all samples in class are similar
- For attacks, different attack types may be very different
- Mean prototype may not represent any attack type well

#### **B. No Confidence Weighting**
- All samples weighted equally
- High-confidence samples should contribute more
- Low-confidence samples may be mislabeled

#### **C. No Multiple Prototypes**
- Single prototype per class
- For heterogeneous classes, need multiple prototypes
- Different attack types need different prototypes

**Better Approach:**
```python
# Option 1: Confidence-weighted prototypes
confidences = model.get_confidence_scores(support_x)
weighted_prototype = (support_embeddings * confidences.unsqueeze(1)).sum(dim=0) / confidences.sum()

# Option 2: Multiple prototypes per class (k-means)
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3)  # 3 prototypes per class
prototypes = kmeans.fit(support_embeddings[mask]).cluster_centers_

# Option 3: Use all support samples (nearest neighbor)
# Don't compute prototypes, use nearest neighbor from support set
```

---

### **6. EMBEDDING QUALITY ISSUES**

**Root Cause:**
- Embeddings depend on **model training quality**
- With only 1 round (now fixed to 10), embeddings weren't well-learned
- Poor embeddings → poor prototypes → poor predictions

**How to Check:**
```python
# After extracting embeddings, check separation
normal_embeddings = support_embeddings[support_y == 0]
attack_embeddings = support_embeddings[support_y == 1]

normal_center = normal_embeddings.mean(dim=0)
attack_center = attack_embeddings.mean(dim=0)
separation = torch.norm(normal_center - attack_center).item()

logger.info(f"Embedding separation: {separation:.4f}")
# If separation < 1.0, embeddings are too close → poor prototypes
```

**Expected:**
- Well-separated embeddings: separation > 2.0
- Poor embeddings: separation < 1.0

---

### **7. PREDICTION LOGIC ISSUES**

**Current:**
```python
# Compute distances to prototypes
distances = torch.cdist(query_embeddings, prototypes, p=2)  # (N_query, num_classes)

# Convert to logits (negative distances)
logits = -distances  # Closer = higher logit

# Predict via argmax
predictions_indices = torch.argmax(logits, dim=1)  # Which prototype is closest
predictions = unique_labels[predictions_indices]  # Map to class labels
```

**Issues:**

#### **A. Distance vs Logit Conversion**
- Using **negative distances** as logits
- No temperature scaling
- May not be well-calibrated

**Better:**
```python
# Use temperature scaling
temperature = 2.0
logits = -distances / temperature
probabilities = torch.softmax(logits, dim=1)
```

#### **B. No Confidence Threshold**
- Always predicts nearest prototype
- No "uncertain" predictions
- May predict wrong class if prototypes are close

**Better:**
```python
# Add confidence threshold
probabilities = torch.softmax(logits, dim=1)
max_prob = probabilities.max(dim=1)[0]
uncertain_mask = max_prob < 0.6  # Low confidence
predictions[uncertain_mask] = -1  # Mark as uncertain
```

---

## 📊 **EVALUATION PIPELINE SUMMARY**

### **Current Pipeline:**

```
┌─────────────────────────────────────────────────────────┐
│ 1. FEDERATED TRAINING (10 rounds)                      │
│    ├─ Clients: Meta-learning on local data              │
│    ├─ Global Model: FedAVG aggregation                 │
│    └─ Validation: Support from VALIDATION (❌ WRONG)   │
│                                                         │
│ 2. BASE MODEL EVALUATION                                │
│    ├─ Support: 300 samples from TRAINING (✅ GOOD)     │
│    ├─ Query: Test data (Known + Normal)                 │
│    ├─ Prototypes: Simple mean (⚠️ SIMPLE)              │
│    └─ Prediction: Nearest prototype (⚠️ BASIC)        │
│                                                         │
│ 3. TTT ADAPTATION                                       │
│    └─ Adapt on zero-day samples                         │
│                                                         │
│ 4. ADAPTED MODEL EVALUATION                             │
│    ├─ Support: 300 samples from TRAINING (✅ GOOD)    │
│    ├─ Query: Test data (ALL including zero-day)        │
│    ├─ Prototypes: Simple mean (⚠️ SIMPLE)              │
│    └─ Prediction: Nearest prototype (⚠️ BASIC)        │
└─────────────────────────────────────────────────────────┘
```

---

## ✅ **RECOMMENDED FIXES**

### **🔴 PRIORITY 1: Fix Validation Evaluation**

**Issue:** Using validation data as support set (data leakage)

**Fix:** Use training data as support set (same as base model evaluation)

**Location:** `main.py` line 3136-3147

**Impact:** More accurate validation metrics, better reflects test performance

---

### **🟠 PRIORITY 2: Improve Prototype Computation**

**Issue:** Simple mean prototype (assumes homogeneous classes)

**Fix Options:**
1. **Confidence-weighted prototypes** (weight by model confidence)
2. **Multiple prototypes per class** (k-means clustering)
3. **Larger support sets** (use all available training data)

**Impact:** Better prototypes → better predictions → +5-10% accuracy

---

### **🟡 PRIORITY 3: Increase Support Set Sizes**

**Issue:** Small support sets (100-300 samples)

**Fix:**
- Validation: 300+ samples (150 per class)
- Base Model: 500+ samples (250 per class)
- Use stratified sampling (ensure all attack types)

**Impact:** More stable prototypes → +3-5% accuracy

---

### **🟢 PRIORITY 4: Add Embedding Quality Checks**

**Issue:** No validation of embedding quality

**Fix:** Add logging to check embedding separation

**Impact:** Early detection of training issues

---

### **⚪ PRIORITY 5: Improve Prediction Logic**

**Issue:** Basic nearest prototype (no temperature, no confidence)

**Fix:**
- Add temperature scaling
- Add confidence threshold
- Better distance-to-probability conversion

**Impact:** Better calibrated predictions → +2-3% accuracy

---

## 🎯 **EXPECTED IMPROVEMENTS**

### **After All Fixes:**

| Metric | Current | After Fixes | Improvement |
|--------|---------|-------------|-------------|
| **Base Model Accuracy** | 47.6% | 75-85%+ | +27-37% |
| **Validation Accuracy** | ~50% | 75-85%+ | +25-35% |
| **ROC-AUC** | 0.108 | 0.75-0.85+ | +0.64-0.74 |
| **Prototype Quality** | Poor | Good | Well-separated |

---

## 🔍 **DEBUGGING CHECKLIST**

When evaluating, check:

1. **Embedding Separation:**
   ```python
   separation = torch.norm(normal_center - attack_center).item()
   # Should be > 2.0
   ```

2. **Prototype Distance:**
   ```python
   prototype_distance = torch.norm(prototypes[0] - prototypes[1]).item()
   # Should be > 3.0
   ```

3. **Support Set Balance:**
   ```python
   support_distribution = torch.bincount(support_y)
   # Should be balanced (equal counts per class)
   ```

4. **Prediction Distribution:**
   ```python
   prediction_counts = torch.bincount(predictions)
   # Should match label distribution (not all one class)
   ```

---

## 📋 **SUMMARY**

### **Root Causes of Low Performance:**

1. **Validation data leakage** (using validation as support) ❌
2. **Simple prototype computation** (mean only, no weighting) ⚠️
3. **Small support sets** (100-300 samples) ⚠️
4. **Insufficient training** (was 1 round, now 10) ✅ FIXED
5. **Embedding quality** (depends on training) ✅ IMPROVING
6. **Methodology mismatch** (training vs evaluation) ⚠️

### **Most Critical Fix:**
**Fix validation evaluation** to use training data as support (not validation data)

This will give more accurate validation metrics and better reflect test performance.

---

**Last Updated**: Deep analysis of evaluation pipeline  
**Confidence Level**: High - Identified multiple issues in evaluation logic  
**Priority**: 🔴 CRITICAL - Fix validation evaluation first

