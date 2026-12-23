# Multiclass to Binary Classification in Meta-Learning: Literature Approaches

## Your Challenge

You have:
- **Multiple attack types** (multiclass: DoS, Reconnaissance, Exploits, etc.)
- **Different sample sizes** per attack type (imbalanced)
- **Binary classification** task (Normal vs Attack)
- **Few-shot meta-learning** (k_shot=10, distributed across 3-5 attack types)

**Problem**: When collapsing multiclass to binary, some attack types may be "hidden" (not appear in support sets), especially with small k_shot.

---

## 📚 Common Approaches in Literature

### **1. One-Class vs. Rest (OCC) Meta-Learning**

**Papers**: Frikha et al. (2020), Oladosu et al. (2020)

**Approach**:
- Each meta-task is "one positive class vs. rest"
- Support set: Only positive class examples (e.g., Normal)
- Query set: Mix of positive and negative (all other classes)
- Model learns to distinguish one class from everything else

**Your Implementation**: ❌ Not using this - you use balanced Normal + Attack support sets

**When to Use**:
- When you have many classes but want binary classification
- When some classes are very rare
- When you want to detect anomalies (one class = normal, rest = anomalies)

---

### **2. Balanced Multi-Class Support Sets (Your Current Approach)**

**Papers**: Prototypical Networks (Snell et al., 2017), Relation Networks (Sung et al., 2018)

**Approach**:
- Support set includes samples from multiple classes
- Each class gets equal representation (balanced)
- For binary: Normal class + multiple attack types combined

**Your Implementation**: ✅ **YES - This is what you're doing!**
- Normal: k_shot samples
- Attack: k_shot samples distributed across 3-5 attack types
- Each attack type gets 2-3 samples (k_shot ÷ num_attack_types)

**Advantages**:
- All attack types appear across tasks (balanced distribution)
- Model sees diversity in support sets
- Prevents overfitting to one attack type

**Limitations**:
- Each attack type gets very few samples (2-3) in support
- May not capture attack-specific patterns well
- Still "few-shot" per attack type

---

### **3. Hierarchical/Coarse-to-Fine Classification**

**Papers**: Many-Class Few-Shot Learning on Multi-Granularity Class Hierarchy (2020)

**Approach**:
- First classify at coarse level (Normal vs Attack)
- Then refine to fine-grained classes (Attack type)
- Uses class hierarchy to reduce complexity

**Your Implementation**: ❌ Not using this - you only do binary classification

**When to Use**:
- When you have many classes (10+)
- When classes have natural hierarchy
- When you want both binary and multiclass predictions

---

### **4. Imbalanced Support Sets with Class Weighting**

**Papers**: Bayesian TAML (Learning to Balance, 2019)

**Approach**:
- Support sets can be imbalanced (more samples from common classes)
- Use class weights or loss weighting to balance importance
- Bayesian approach learns to balance task-specific vs. shared knowledge

**Your Implementation**: ⚠️ **Partially** - You balance support sets, but don't use class weighting

**When to Use**:
- When classes are naturally imbalanced
- When you want to prioritize certain classes
- When you have very different sample sizes per class

---

### **5. Query Set Diversity (Negative Sampling from Other Classes)**

**Papers**: Meta-learning for Robust Anomaly Detection (Kumagai et al., 2023)

**Approach**:
- Support set: One class (e.g., Normal)
- Query set: Mix of positive + negatives from ALL other classes
- Forces model to learn discriminative features against diverse negatives

**Your Implementation**: ⚠️ **Partially** - Query sets include diverse attack types, but support also has attacks

**When to Use**:
- When you want to detect unseen anomalies
- When support set is limited
- When you want to generalize to hidden classes

---

### **6. Contrastive Learning for Anomaly Detection**

**Papers**: Meta-CAD (2024), Contrastive Meta-Learning

**Approach**:
- Use contrastive loss to push normal samples together
- Push attack samples far from normal
- Helps detect hidden/unseen attack types

**Your Implementation**: ❌ Not using contrastive learning

**When to Use**:
- When you have many attack types
- When you want to detect unseen attacks
- When you want better generalization

---

## 🔍 How Your Implementation Compares

### **What You're Doing (Balanced Multi-Attack Support Sets)**:

```python
# Your approach:
Support Set:
  - Normal: 10 samples (k_shot)
  - Attack: 10 samples total, distributed across 3-5 attack types
    - Attack Type 1: 2-3 samples
    - Attack Type 2: 2-3 samples
    - Attack Type 3: 2-3 samples
    - Attack Type 4: 2-3 samples
    - Attack Type 5: 2-3 samples

Query Set:
  - Matches support set attack types (same 3-5 types)
  - 80% Normal, 20% Attack (training)
```

**This is similar to**: **Prototypical Networks with balanced multi-class support**

**Advantages**:
- ✅ All attack types appear across tasks (no completely hidden types)
- ✅ Balanced distribution prevents bias toward one attack type
- ✅ Model learns general "attack" features, not specific attack types

**Limitations**:
- ⚠️ Each attack type gets very few samples (2-3) - may not learn attack-specific patterns
- ⚠️ Still few-shot per attack type (true few-shot, but challenging)
- ⚠️ May not generalize well to completely unseen attack types

---

## 📊 Literature Recommendations for Your Case

### **Option 1: Keep Current Approach (Balanced Multi-Attack) ✅ RECOMMENDED**

**Why**:
- Already implemented and working
- Ensures all attack types are represented
- Good for binary classification with many attack types

**Improvements**:
- Increase k_shot to 15-20 (more samples per attack type)
- Use class weighting in loss function (weight rare attack types more)
- Add contrastive loss component

---

### **Option 2: One-Class Meta-Learning (OCC)**

**How it works**:
- Support: Only Normal samples (k_shot)
- Query: Mix of Normal + all attack types
- Model learns "what is normal" vs "everything else"

**Advantages**:
- Better for anomaly detection
- Handles unseen attack types well
- Simpler support set construction

**Disadvantages**:
- May not learn attack-specific patterns
- Harder to distinguish between attack types

**Implementation**:
```python
# Support set: Only Normal
support_x = normal_samples[:k_shot]
support_y = torch.zeros(k_shot)  # All Normal

# Query set: Normal + all attack types
query_x = normal_samples[k_shot:] + all_attack_samples
query_y = [0] * len(normal_samples[k_shot:]) + [1] * len(all_attack_samples)
```

---

### **Option 3: Hierarchical Classification**

**How it works**:
- Level 1: Binary (Normal vs Attack) - few-shot
- Level 2: Multiclass (Attack type) - if needed

**Advantages**:
- Can do both binary and multiclass
- Reduces complexity at each level
- Better for many classes

**Disadvantages**:
- More complex architecture
- Requires two-stage training

---

### **Option 4: Imbalanced Support with Adaptive Sampling**

**How it works**:
- Support set: More samples from common attack types, fewer from rare
- Use adaptive sampling to ensure rare types still appear
- Use class weights in loss to balance importance

**Advantages**:
- Handles natural imbalance
- Rare types still represented
- More realistic (matches real-world distribution)

**Disadvantages**:
- More complex sampling logic
- May bias toward common types

---

## 🎯 Best Practices from Literature

### **1. Support Set Design**

**Your Current**: ✅ Good
- Balanced across attack types
- All types represented
- Fixed k_shot per class

**Literature Suggests**:
- ✅ What you're doing (balanced multi-attack)
- OR: One-class support (only Normal)
- OR: Adaptive sampling (more from common, less from rare)

---

### **2. Query Set Design**

**Your Current**: ✅ Good
- Matches support set attack types
- 80% Normal, 20% Attack

**Literature Suggests**:
- ✅ What you're doing (matches support)
- OR: Include ALL attack types in query (even if not in support) - forces generalization
- OR: More diverse query set (more attack types than support)

**Recommendation**: Try including ALL attack types in query set, even if not in support:
```python
# Query set: Normal + ALL attack types (not just support types)
query_attack_types = ALL_KNOWN_ATTACK_TYPES  # Not just 3-5 from support
```

---

### **3. Loss Function Design**

**Your Current**: Standard cross-entropy

**Literature Suggests**:
- ✅ Class-weighted loss (weight rare attack types more)
- ✅ Focal loss (focus on hard examples)
- ✅ Contrastive loss (push normal together, attacks away)
- ✅ Prototype-based loss (distance to prototypes)

**Recommendation**: Add class weighting:
```python
# Weight rare attack types more
class_weights = compute_class_weights(attack_type_counts)
loss = F.cross_entropy(logits, labels, weight=class_weights)
```

---

### **4. Task Sampling Strategy**

**Your Current**: ✅ Good
- Balanced distribution across all tasks
- Pre-shuffled pool ensures equal representation

**Literature Suggests**:
- ✅ What you're doing (balanced)
- OR: Curriculum learning (easy tasks first, hard tasks later)
- OR: Hard negative mining (focus on difficult attack types)

---

## 📈 Performance Comparison

### **Your Approach (Balanced Multi-Attack)**:
- **Pros**: All types represented, balanced, good for binary classification
- **Cons**: Very few samples per attack type (2-3), may not learn attack-specific patterns

### **One-Class Meta-Learning**:
- **Pros**: Better for anomaly detection, handles unseen attacks well
- **Cons**: Doesn't learn attack-specific patterns, may have higher false positives

### **Hierarchical Classification**:
- **Pros**: Can do both binary and multiclass, reduces complexity
- **Cons**: More complex, requires two-stage training

### **Imbalanced with Weighting**:
- **Pros**: Handles natural imbalance, more realistic
- **Cons**: May bias toward common types, more complex

---

## 🚀 Recommendations for Your System

### **Short-term (Keep Current + Enhancements)**:

1. **Increase k_shot to 15-20** (more samples per attack type)
2. **Add class weighting** in loss function
3. **Include ALL attack types in query set** (not just support types)
4. **Add contrastive loss component**

### **Medium-term (Experiment with Alternatives)**:

1. **Try One-Class Meta-Learning** for comparison
2. **Implement adaptive sampling** for imbalanced classes
3. **Add focal loss** for hard example mining

### **Long-term (Advanced Techniques)**:

1. **Hierarchical classification** (binary + multiclass)
2. **Contrastive meta-learning** for better generalization
3. **Uncertainty estimation** for detecting unseen attacks

---

## 📚 Key Papers to Read

1. **Frikha et al. (2020)**: "Few-Shot One-Class Classification"
   - One-class meta-learning for anomaly detection
   - https://arxiv.org/abs/2007.04146

2. **Snell et al. (2017)**: "Prototypical Networks for Few-shot Learning"
   - Your approach is based on this
   - https://arxiv.org/abs/1703.05175

3. **Bayesian TAML (2019)**: "Learning to Balance: Bayesian Meta-Learning for Imbalanced Tasks"
   - Handles class imbalance in meta-learning
   - https://arxiv.org/abs/1905.12917

4. **Kumagai et al. (2023)**: "Meta-learning for Robust Anomaly Detection"
   - Query set diversity for unseen anomalies
   - https://proceedings.mlr.press/v206/kumagai23a.html

5. **Meta-CAD (2024)**: Contrastive anomaly detection
   - Contrastive learning for hidden attacks
   - https://www.sciencedirect.com/science/article/abs/pii/S1389128625004827

---

## 💡 Summary

**Your current approach (Balanced Multi-Attack Support Sets) is well-aligned with literature**, specifically:
- Prototypical Networks with balanced multi-class support
- Ensures all attack types are represented
- Good for binary classification with many attack types

**Main improvements from literature**:
1. Include ALL attack types in query set (not just support types)
2. Add class weighting for imbalanced classes
3. Consider one-class meta-learning for comparison
4. Add contrastive loss for better generalization

**Your implementation is already following best practices!** The main enhancement would be to include more attack types in query sets to force better generalization to hidden/unseen attack types.

