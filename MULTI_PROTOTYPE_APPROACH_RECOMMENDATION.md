# Multi-Prototype Approach: Primary Recommendation for Fuzzers and Worms

## ✅ **Acknowledgement: Few-Shot Learning Already Implemented**

You are **absolutely correct** - few-shot learning is **already implemented** in the system:

### **Current Few-Shot Learning Implementation:**

1. **Model Architecture**: `TransductiveFewShotModel` - explicitly a few-shot learning model
2. **Meta-Learning Framework**: Uses episodic training with support/query sets
3. **Current Configuration**:
   - `k_shot: int = 10` - distributed across 3-5 attack types (2-3 samples per attack type)
   - `num_meta_tasks: int = 50` - number of meta-learning tasks
   - `meta_epochs: int = 20` - meta-training epochs
   - `support_set_size_per_class: int = 300` - for evaluation

4. **Transductive Learning**: Uses pseudo-labels for query sets (true transductive meta-learning)

**Therefore, the recommendation for "few-shot learning" was incorrect** - it's already there! The focus should be on **better utilizing** the existing few-shot framework and implementing **multi-prototype approach**.

---

## 🎯 **Primary Recommendation: Multi-Prototype Approach**

### **Current Problem: Single Prototype Per Class**

The system currently uses **one prototype per class**:
- **Normal prototype**: Mean embedding of all Normal samples
- **Attack prototype**: Mean embedding of all Attack samples (all known attack types combined)

**Why This Fails for Fuzzers and Worms:**

1. **Fuzzers**: Similar to Normal → gets averaged into Attack prototype → loses distinctiveness
2. **Worms**: Extremely rare (130 samples) → gets overwhelmed by common attacks in Attack prototype
3. **Single prototype cannot capture diversity**: Different attack types have very different patterns

### **Solution: Multi-Prototype Per Class**

Instead of one prototype per class, use **multiple prototypes**:

#### **Proposed Architecture:**

```
Normal Class:
  - Prototype 1: Normal traffic (baseline)
  - Prototype 2: Normal with variations (optional)

Attack Class:
  - Prototype 1: Generic attacks (40,000 samples)
  - Prototype 2: Exploits (33,393 samples)
  - Prototype 3: DoS (12,264 samples)
  - Prototype 4: Reconnaissance (10,491 samples)
  - Prototype 5: Fuzzers (18,184 samples) ⭐ Helps distinguish fuzzing patterns
  - Prototype 6: Analysis (2,000 samples)
  - Prototype 7: Backdoor (1,746 samples)
  - Prototype 8: Shellcode (1,133 samples)
  - Prototype 9: Worms (130 samples) ⭐ Gives worms a dedicated representation
```

#### **Classification Logic:**

Instead of:
```python
# Current: Single prototype per class
distances = torch.cdist(embeddings, [normal_proto, attack_proto])
prediction = torch.argmin(distances, dim=1)  # Closer to Normal or Attack?
```

Use:
```python
# Multi-prototype: Multiple prototypes per class
normal_prototypes = [normal_proto_1, normal_proto_2]  # 1-2 prototypes
attack_prototypes = [generic_proto, exploits_proto, dos_proto, ..., worms_proto]  # 8-9 prototypes

# Compute distances to all prototypes
normal_distances = torch.cdist(embeddings, normal_prototypes)  # [batch, num_normal_protos]
attack_distances = torch.cdist(embeddings, attack_prototypes)  # [batch, num_attack_protos]

# Use minimum distance to each class
min_normal_dist = normal_distances.min(dim=1)[0]  # [batch]
min_attack_dist = attack_distances.min(dim=1)[0]  # [batch]

# Classify based on minimum distance
distances_to_classes = torch.stack([min_normal_dist, min_attack_dist], dim=1)  # [batch, 2]
prediction = torch.argmin(distances_to_classes, dim=1)  # Closer to Normal or Attack?
```

#### **Benefits:**

1. **Fuzzers**: Gets dedicated prototype → better separation from Normal
2. **Worms**: Gets dedicated prototype → not overwhelmed by common attacks
3. **Better representation**: Each attack type has its own prototype
4. **Improved zero-day detection**: Zero-day attacks can be compared to all attack prototypes, not just one averaged prototype

---

## 🔧 **Implementation Plan**

### **Phase 1: Multi-Prototype Computation**

**File**: `models/transductive_fewshot_model.py`

**Current Method**: `compute_prototypes()`
```python
def compute_prototypes(self, embeddings, labels):
    # Current: Single prototype per class
    normal_proto = embeddings[labels == 0].mean(dim=0)
    attack_proto = embeddings[labels == 1].mean(dim=0)
    return [normal_proto, attack_proto]
```

**New Method**: `compute_multi_prototypes()`
```python
def compute_multi_prototypes(self, embeddings, labels, multiclass_labels=None):
    """
    Compute multiple prototypes per class:
    - Normal: 1-2 prototypes
    - Attack: One prototype per attack type (if multiclass_labels provided)
    """
    normal_indices = (labels == 0)
    attack_indices = (labels == 1)
    
    # Normal prototypes (1-2 prototypes)
    normal_embeddings = embeddings[normal_indices]
    normal_proto = normal_embeddings.mean(dim=0)  # Single prototype for Normal
    
    # Attack prototypes (one per attack type)
    if multiclass_labels is not None:
        attack_prototypes = {}
        unique_attack_types = torch.unique(multiclass_labels[attack_indices])
        
        for attack_type in unique_attack_types:
            if attack_type > 0:  # Skip Normal (0)
                type_indices = (multiclass_labels == attack_type) & attack_indices
                if type_indices.sum() > 0:
                    attack_prototypes[attack_type] = embeddings[type_indices].mean(dim=0)
        
        return {
            'normal': [normal_proto],
            'attack': list(attack_prototypes.values()),
            'attack_labels': list(attack_prototypes.keys())
        }
    else:
        # Fallback: Single attack prototype if multiclass labels not available
        attack_proto = embeddings[attack_indices].mean(dim=0)
        return {
            'normal': [normal_proto],
            'attack': [attack_proto],
            'attack_labels': [1]  # Binary attack label
        }
```

### **Phase 2: Multi-Prototype Classification**

**File**: `models/transductive_fewshot_model.py`

**Current Method**: `forward_with_prototypes()`
```python
def forward_with_prototypes(self, x, prototypes, prototype_labels):
    embeddings = self.extract_embeddings(x)
    distances = torch.cdist(embeddings, prototypes)
    logits = -distances / temperature
    probs = F.softmax(logits, dim=1)
    return probs
```

**New Method**: `forward_with_multi_prototypes()`
```python
def forward_with_multi_prototypes(self, x, multi_prototypes, temperature=2.0):
    """
    Classify using multi-prototype approach:
    - Compute distances to all prototypes
    - Use minimum distance to each class
    - Classify based on closest class
    """
    embeddings = self.extract_embeddings(x)
    
    normal_prototypes = multi_prototypes['normal']
    attack_prototypes = multi_prototypes['attack']
    
    # Compute distances to all prototypes
    normal_distances = torch.cdist(embeddings, torch.stack(normal_prototypes))  # [batch, num_normal_protos]
    attack_distances = torch.cdist(embeddings, torch.stack(attack_prototypes))  # [batch, num_attack_protos]
    
    # Use minimum distance to each class
    min_normal_dist = normal_distances.min(dim=1)[0]  # [batch]
    min_attack_dist = attack_distances.min(dim=1)[0]  # [batch]
    
    # Stack for classification
    class_distances = torch.stack([min_normal_dist, min_attack_dist], dim=1)  # [batch, 2]
    
    # Convert to logits (negative distances)
    logits = -class_distances / temperature
    
    # Softmax for probabilities
    probs = F.softmax(logits, dim=1)
    
    return probs
```

### **Phase 3: Update Evaluation Logic**

**File**: `main.py`

**Current**: Uses `compute_prototypes()` and `forward_with_prototypes()`

**New**: Use `compute_multi_prototypes()` and `forward_with_multi_prototypes()`

**Key Changes**:
1. Pass `multiclass_labels` to prototype computation
2. Use multi-prototype classification in evaluation
3. Update TTT to use multi-prototypes

---

## 📊 **Expected Impact**

### **For Fuzzers:**
- **Current**: 18.6% base recall (clustered near Normal prototype)
- **Expected**: 40-60% base recall (dedicated Fuzzers prototype separates from Normal)
- **Improvement**: +20-40% recall

### **For Worms:**
- **Current**: 6.8% base recall (overwhelmed in single Attack prototype)
- **Expected**: 30-50% base recall (dedicated Worms prototype gives representation)
- **Improvement**: +20-40% recall

### **For Backdoor:**
- **Current**: 95% base recall (already excellent)
- **Expected**: 95-97% base recall (maintains performance, slight improvement)
- **Improvement**: +0-2% recall (already near ceiling)

---

## 🎯 **Better Utilization of Existing Few-Shot Learning**

While few-shot learning is already implemented, we can **better utilize it** for rare attacks:

### **1. Attack-Type-Specific Few-Shot Tasks**

**Current**: All meta-tasks include 3-5 random attack types

**Proposed**: Create specialized meta-tasks for rare attacks:
```python
# Create rare-attack-focused meta-tasks
rare_attack_meta_tasks = create_meta_tasks(
    data_x, data_y,
    k_shot=5,  # Lower k_shot for rare attacks
    n_query=30,
    n_tasks=20,  # Additional tasks focused on rare attacks
    focus_attack_types=[9, 8, 2],  # Worms, Shellcode, Analysis
    min_samples_per_type=100  # Ensure rare types are included
)
```

### **2. Adaptive k_shot**

**Current**: Fixed `k_shot=10` for all attack types

**Proposed**: Adaptive k_shot based on attack type frequency:
```python
def get_adaptive_k_shot(attack_type, base_k_shot=10):
    """
    Use lower k_shot for rare attacks, higher for common attacks
    """
    attack_frequencies = {
        1: 18184,  # Fuzzers: common
        2: 2000,   # Analysis: rare
        3: 1746,   # Backdoor: rare
        8: 1133,   # Shellcode: rare
        9: 130     # Worms: very rare
    }
    
    frequency = attack_frequencies.get(attack_type, 10000)
    
    if frequency < 2000:
        return max(1, base_k_shot // 3)  # Very rare: 1-3 shots
    elif frequency < 5000:
        return base_k_shot // 2  # Rare: 5 shots
    else:
        return base_k_shot  # Common: 10 shots
```

### **3. Few-Shot Fine-Tuning for Zero-Day**

**Current**: TTT adapts model to test distribution

**Proposed**: Use few-shot learning framework for zero-day adaptation:
```python
# Create few-shot task with zero-day samples as query set
zero_day_meta_task = create_meta_tasks(
    support_x=known_attack_samples,
    support_y=known_attack_labels,
    query_x=zero_day_samples,  # Zero-day as query
    query_y=None,  # Unlabeled (transductive)
    k_shot=5,
    n_query=len(zero_day_samples),
    n_tasks=1
)

# Fine-tune using few-shot meta-learning
model.meta_train([zero_day_meta_task], meta_epochs=10)
```

---

## 📋 **Summary**

1. ✅ **Few-shot learning is already implemented** - no need to add it
2. ⭐ **Multi-prototype approach is the primary recommendation** - addresses Fuzzers and Worms performance
3. 🔧 **Better few-shot utilization** - can improve rare attack handling
4. 📊 **Expected improvements**: +20-40% recall for Fuzzers and Worms

**Next Steps:**
1. Implement multi-prototype computation
2. Implement multi-prototype classification
3. Update evaluation logic
4. Test on Fuzzers and Worms zero-day scenarios

