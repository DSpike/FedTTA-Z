# Addressing Top Three Root Causes: Implementation Guide

## 🎯 **Overview**

This document provides **concrete, implementable solutions** for the top three root causes of poor overall system robustness:

1. **Embedding Quality**: Only 63% of attack samples closer to Attack prototype (target >80%)
2. **Prototype Representation**: Single prototype may not capture diverse attack types
3. **Class Imbalance**: Severe imbalance in known attacks (some types rare)

---

## 🔧 **Root Cause 1: Poor Embedding Quality (63% → >80%)**

### **Problem Statement**

**Current**: Only 63% of attack samples are closer to Attack prototype (should be >80%)  
**Impact**: Poor embedding separation → Poor classification → Low accuracy/recall  
**Target**: >80% attack samples closer to Attack prototype

### **Solution 1A: Strengthen Contrastive Loss (IMMEDIATE - High Impact)** ⭐⭐⭐

#### **Current Configuration**

**Location**: `config.py`, lines 116-122

```python
contrastive_loss_weight: float = 1.0  # Current
contrastive_margin: float = 2.0       # Current
```

#### **Recommended Changes**

```python
# In config.py - Update lines 120-121
contrastive_loss_weight: float = 1.3  # Increase from 1.0 to 1.3 (gradual increase)
contrastive_margin: float = 2.3       # Increase from 2.0 to 2.3 (gradual increase)
```

**Rationale**:
- **Gradual increase**: 1.0 → 1.3 (not too aggressive, avoid regression)
- **Expected improvement**: +10-15% attack samples closer to Attack prototype (63% → 73-78%)
- **Risk**: Low (moderate increase)

#### **How It Works**

The contrastive loss (in `models/transductive_fewshot_model.py`, lines 162-226) does two things:

1. **Intra-class loss**: Pulls same-class samples together
2. **Inter-class loss**: Pushes different-class samples apart (with margin)

**Increasing weight/margin** strengthens both effects, improving embedding separation.

---

### **Solution 1B: Adaptive Contrastive Loss (ADVANCED - Higher Impact)** ⭐⭐

#### **Implementation**

**Location**: `models/transductive_fewshot_model.py`, lines 1632-1641

**Current Code**:
```python
contrive_loss_value = compute_contrastive_loss(
    embeddings=all_embeddings,
    labels=all_labels,
    margin=contrastive_margin,
    temperature=contrastive_temperature
)
contrastive_weight = getattr(config, 'contrastive_loss_weight', 0.2)
total_loss = classification_loss + contrastive_weight * contrastive_loss_value
```

**Enhanced Code** (add after line 1641):
```python
# Adaptive contrastive loss: Increase weight over training
# Stronger separation as model learns more
if hasattr(config, 'use_adaptive_contrastive') and config.use_adaptive_contrastive:
    # Compute current epoch/round (if available)
    current_epoch = getattr(config, 'current_meta_epoch', 0)
    max_epochs = getattr(config, 'meta_epochs', 20)
    
    # Linearly increase contrastive weight from base to 1.5x base
    base_weight = getattr(config, 'contrastive_loss_weight', 1.0)
    adaptive_weight = base_weight * (1.0 + 0.5 * (current_epoch / max_epochs))
    contrastive_weight = adaptive_weight
else:
    contrastive_weight = getattr(config, 'contrastive_loss_weight', 0.2)

total_loss = classification_loss + contrastive_weight * contrastive_loss_value
```

**Add to config.py**:
```python
# === CONTRASTIVE LOSS CONFIGURATION ===
use_contrastive_loss: bool = True
contrastive_loss_weight: float = 1.0  # Base weight (will adapt if adaptive enabled)
contrastive_margin: float = 2.0
contrastive_temperature: float = 0.1
use_adaptive_contrastive: bool = True  # NEW: Enable adaptive contrastive loss
```

**Expected Improvement**: +15-20% embedding quality (63% → 78-83%)

---

### **Solution 1C: Embedding Regularization (OPTIONAL - Moderate Impact)** ⭐

#### **Add Triplet Loss (Alternative/Complementary to Contrastive Loss)**

**Location**: Create new file `models/triplet_loss.py`

```python
"""
Triplet Loss for Better Embedding Separation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_triplet_loss(embeddings, labels, margin=1.0):
    """
    Triplet loss: Pull anchor and positive together, push anchor and negative apart
    
    Args:
        embeddings: Sample embeddings [N, embedding_dim]
        labels: Class labels [N]
        margin: Minimum distance between anchor-positive and anchor-negative pairs
    
    Returns:
        loss: Triplet loss value
    """
    # Normalize embeddings
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    
    # Compute pairwise distances
    distances = torch.cdist(embeddings_norm, embeddings_norm, p=2)  # [N, N]
    
    # Find positive pairs (same class) and negative pairs (different class)
    labels_expanded = labels.unsqueeze(0)  # [1, N]
    same_class = (labels_expanded == labels_expanded.t()).float()  # [N, N]
    different_class = 1.0 - same_class
    
    # Remove diagonal
    eye_mask = torch.eye(len(embeddings), device=embeddings.device)
    same_class = same_class * (1 - eye_mask)
    different_class = different_class * (1 - eye_mask)
    
    # For each sample (anchor), find closest positive and closest negative
    triplet_losses = []
    for i in range(len(embeddings)):
        # Positive: same class (closest positive)
        positive_mask = same_class[i] > 0.5
        if positive_mask.sum() > 0:
            positive_dist = distances[i][positive_mask].min()
        else:
            continue  # Skip if no positive pair
        
        # Negative: different class (closest negative)
        negative_mask = different_class[i] > 0.5
        if negative_mask.sum() > 0:
            negative_dist = distances[i][negative_mask].min()
        else:
            continue  # Skip if no negative pair
        
        # Triplet loss: max(0, margin + positive_dist - negative_dist)
        triplet_loss = F.relu(margin + positive_dist - negative_dist)
        triplet_losses.append(triplet_loss)
    
    if len(triplet_losses) > 0:
        return torch.stack(triplet_losses).mean()
    else:
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
```

**Integration** (in `models/transductive_fewshot_model.py`, after contrastive loss):
```python
# Add triplet loss if enabled
triplet_loss_value = torch.tensor(0.0, device=support_embeddings.device)
if hasattr(config, 'use_triplet_loss') and config.use_triplet_loss:
    from models.triplet_loss import compute_triplet_loss
    triplet_margin = getattr(config, 'triplet_margin', 1.0)
    triplet_loss_value = compute_triplet_loss(
        embeddings=all_embeddings,
        labels=all_labels,
        margin=triplet_margin
    )

# Add to total loss
triplet_weight = getattr(config, 'triplet_loss_weight', 0.3) if hasattr(config, 'use_triplet_loss') and config.use_triplet_loss else 0.0
total_loss = classification_loss + contrastive_weight * contrastive_loss_value + triplet_weight * triplet_loss_value
```

**Add to config.py**:
```python
use_triplet_loss: bool = False  # Optional: Enable for stronger embedding separation
triplet_loss_weight: float = 0.3
triplet_margin: float = 1.0
```

**Expected Improvement**: +5-10% additional embedding quality (if used with contrastive loss)

---

## 🎯 **Root Cause 2: Single Prototype Cannot Capture Diverse Attack Types**

### **Problem Statement**

**Current**: Single prototype per class (Normal, Attack)  
**Problem**: Attack types are diverse (9 different types) - single prototype may not represent all well  
**Impact**: Poor representation of rare attack types → Lower recall  
**Target**: Better prototype representation (multi-prototype or stratified support set)

### **Solution 2A: Stratified Support Set Selection (IMMEDIATE - High Impact)** ⭐⭐⭐

#### **Current Implementation**

**Location**: `main.py` - Support set creation (around line 4700-4750)

**Current**: Random or balanced sampling (300 Normal + 300 Attack)

#### **Enhanced Implementation**

**Add to `main.py`** (create function before support set creation):

```python
def create_stratified_support_set(X_train, y_train, multiclass_labels, 
                                   support_size_per_class=300, config=None):
    """
    Create stratified support set that represents all attack types
    
    Args:
        X_train: Training features
        y_train: Binary labels (0=Normal, 1=Attack)
        multiclass_labels: Multi-class labels (0=Normal, 1-9=Attack types)
        support_size_per_class: Samples per class (default: 300)
        config: Configuration object
    
    Returns:
        support_indices: Indices of selected support samples
        support_X: Support set features
        support_y: Support set binary labels
    """
    import numpy as np
    
    # Separate Normal and Attack samples
    normal_mask = (y_train == 0)
    attack_mask = (y_train == 1)
    
    # Get Normal samples
    normal_indices = np.where(normal_mask)[0]
    np.random.shuffle(normal_indices)
    
    # Get Attack samples with stratification by attack type
    attack_indices_all = np.where(attack_mask)[0]
    attack_labels = multiclass_labels[attack_mask]
    
    # Get unique attack types (excluding Normal=0)
    unique_attack_types = np.unique(attack_labels)
    unique_attack_types = unique_attack_types[unique_attack_types > 0]  # Exclude Normal
    
    # Stratified sampling: Ensure each attack type is represented
    attack_samples_per_type = support_size_per_class // len(unique_attack_types)
    min_samples_per_type = 10  # Minimum samples per attack type
    attack_samples_per_type = max(attack_samples_per_type, min_samples_per_type)
    
    selected_attack_indices = []
    
    for attack_type in unique_attack_types:
        # Get indices for this attack type
        type_mask = (attack_labels == attack_type)
        type_indices = attack_indices_all[type_mask]
        
        if len(type_indices) >= attack_samples_per_type:
            # Sample randomly
            np.random.shuffle(type_indices)
            selected_attack_indices.extend(type_indices[:attack_samples_per_type])
        else:
            # Use all available (rare attack type)
            selected_attack_indices.extend(type_indices)
            logger.warning(f"⚠️ Attack type {attack_type} has only {len(type_indices)} samples (<{attack_samples_per_type})")
    
    # Ensure we have exactly support_size_per_class attack samples (or as close as possible)
    if len(selected_attack_indices) < support_size_per_class:
        # Fill remaining with random attack samples
        remaining_needed = support_size_per_class - len(selected_attack_indices)
        remaining_attack_indices = [idx for idx in attack_indices_all if idx not in selected_attack_indices]
        np.random.shuffle(remaining_attack_indices)
        selected_attack_indices.extend(remaining_attack_indices[:remaining_needed])
    elif len(selected_attack_indices) > support_size_per_class:
        # Randomly downsample if we have too many
        np.random.shuffle(selected_attack_indices)
        selected_attack_indices = selected_attack_indices[:support_size_per_class]
    
    # Combine Normal and Attack
    selected_normal_indices = normal_indices[:support_size_per_class]
    all_support_indices = np.concatenate([selected_normal_indices, selected_attack_indices])
    
    # Shuffle to avoid ordering bias
    np.random.shuffle(all_support_indices)
    
    support_X = X_train[all_support_indices]
    support_y = y_train[all_support_indices]
    
    logger.info(f"✅ Created stratified support set:")
    logger.info(f"   Normal samples: {len(selected_normal_indices)}")
    logger.info(f"   Attack samples: {len(selected_attack_indices)} (stratified across {len(unique_attack_types)} attack types)")
    logger.info(f"   Total support set size: {len(all_support_indices)}")
    
    return all_support_indices, support_X, support_y
```

**Update Support Set Creation** (in `main.py`, replace existing support set creation):

```python
# OLD: Random/balanced sampling
# support_indices = np.random.choice(len(X_train_filtered), size=support_set_size, replace=False)

# NEW: Stratified sampling
support_indices, support_X, support_y = create_stratified_support_set(
    X_train=X_train_filtered,
    y_train=y_train_filtered,
    multiclass_labels=train_multiclass_labels_filtered,
    support_size_per_class=config.support_set_size_per_class,
    config=config
)

# Convert to tensors
support_x = torch.tensor(support_X, dtype=torch.float32)
support_y = torch.tensor(support_y, dtype=torch.long)
```

**Expected Improvement**: +5-10% overall recall (better representation of rare attack types)

---

### **Solution 2B: Multi-Prototype Representation (ADVANCED - High Impact)** ⭐⭐

#### **Implementation**

**Location**: `models/transductive_fewshot_model.py`, modify `compute_prototypes` method (line 1078-1115)

**Current Implementation**:
```python
def compute_prototypes(self, support_x: torch.Tensor, support_y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single prototype per class"""
    unique_labels = torch.unique(support_y)
    prototypes = []
    for label in unique_labels:
        mask = (support_y == label)
        prototype = support_embeddings[mask].mean(dim=0)  # Single prototype
        prototypes.append(prototype)
    return torch.stack(prototypes), unique_labels
```

**Enhanced Implementation**:
```python
def compute_prototypes(self, support_x: torch.Tensor, support_y: torch.Tensor, 
                      num_prototypes_per_class: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute prototypes from support set.
    Supports multi-prototype representation (clustering).
    
    Args:
        support_x: Support set features
        support_y: Support set labels
        num_prototypes_per_class: Number of prototypes per class (1=single, >1=multi-prototype)
    
    Returns:
        prototypes: Class prototypes [num_classes * num_prototypes_per_class, embedding_dim]
        unique_labels: Unique class labels [num_classes]
    """
    device = next(self.parameters()).device
    support_x = support_x.to(device)
    support_y = support_y.to(device)
    
    # Extract embeddings
    support_embeddings = self.extract_embeddings(support_x)  # (N_support, embedding_dim)
    
    unique_labels = torch.unique(support_y)
    all_prototypes = []
    
    for label in unique_labels:
        mask = (support_y == label)
        class_embeddings = support_embeddings[mask]
        
        if num_prototypes_per_class == 1:
            # Single prototype (original behavior)
            prototype = class_embeddings.mean(dim=0)
            all_prototypes.append(prototype)
        else:
            # Multi-prototype: Cluster embeddings into k clusters
            from sklearn.cluster import KMeans
            import numpy as np
            
            n_samples = class_embeddings.shape[0]
            k = min(num_prototypes_per_class, n_samples)  # Can't have more prototypes than samples
            
            if n_samples >= k:
                # Cluster embeddings
                embeddings_np = class_embeddings.detach().cpu().numpy()
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(embeddings_np)
                
                # Compute prototype for each cluster
                for cluster_id in range(k):
                    cluster_mask = (cluster_labels == cluster_id)
                    if cluster_mask.sum() > 0:
                        cluster_prototype = class_embeddings[cluster_mask].mean(dim=0)
                        all_prototypes.append(cluster_prototype)
            else:
                # Fallback: Single prototype if not enough samples
                prototype = class_embeddings.mean(dim=0)
                all_prototypes.append(prototype)
    
    if len(all_prototypes) == 0:
        raise ValueError(f"No prototypes computed! unique_labels: {unique_labels.tolist()}")
    
    prototypes = torch.stack(all_prototypes)  # [num_total_prototypes, embedding_dim]
    
    return prototypes, unique_labels
```

**Update Prediction Method** (`forward_with_prototypes`, around line 1170):

```python
def forward_with_prototypes(self, query_x: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """
    Forward pass with multi-prototype support.
    Classify based on distance to nearest prototype of each class.
    """
    query_embeddings = self.extract_embeddings(query_x)  # [N_query, embedding_dim]
    
    # Compute distances to all prototypes
    distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0)  # [N_query, num_prototypes]
    
    # Group prototypes by class
    # Note: If multi-prototype, we need to know which prototypes belong to which class
    # For now, assume first half are Normal, second half are Attack (or use class labels if passed)
    
    # For simplicity: If we have 2 classes and k prototypes per class
    # prototypes[0:k] = Normal, prototypes[k:2k] = Attack
    num_classes = 2  # Binary classification
    prototypes_per_class = prototypes.shape[0] // num_classes
    
    # For each query sample, find minimum distance to each class
    query_logits = []
    for i in range(query_embeddings.shape[0]):
        class_distances = []
        for class_id in range(num_classes):
            class_start = class_id * prototypes_per_class
            class_end = (class_id + 1) * prototypes_per_class
            class_proto_distances = distances[i, class_start:class_end]
            min_distance = class_proto_distances.min()  # Distance to closest prototype of this class
            class_distances.append(-min_distance)  # Negative distance = logit (closer = higher logit)
        
        query_logits.append(class_distances)
    
    logits = torch.stack(query_logits)  # [N_query, num_classes]
    
    return logits
```

**Add to config.py**:
```python
# === PROTOTYPE CONFIGURATION ===
num_prototypes_per_class: int = 1  # 1=single prototype, >1=multi-prototype (clustering)
# Recommended: num_prototypes_per_class = 3-5 for attacks, 1 for Normal
```

**Update call site** (in `main.py`, line 4754):
```python
# OLD
prototypes, unique_labels = global_model.compute_prototypes(support_x, support_y)

# NEW
num_attack_prototypes = getattr(config, 'num_prototypes_per_class', 1)
prototypes, unique_labels = global_model.compute_prototypes(
    support_x, support_y, 
    num_prototypes_per_class=num_attack_prototypes
)
```

**Expected Improvement**: +10-15% overall recall (better representation of diverse attacks)

---

## ⚖️ **Root Cause 3: Severe Class Imbalance**

### **Problem Statement**

**Current**: Severe imbalance in known attacks (some types have 130 samples, others have 40,000)  
**Impact**: Model learns common attacks well but misses rare attacks → Lower recall  
**Target**: Better handling of rare attack types

### **Solution 3A: Class-Weighted Loss (IMMEDIATE - High Impact)** ⭐⭐⭐

#### **Current Implementation**

**Location**: `models/transductive_fewshot_model.py`, class weight computation (line 118-159)

**Current**: Uses `compute_effective_class_weights` with `beta=0.9999`

#### **Enhanced Implementation**

**Update class weight computation** (modify `compute_effective_class_weights`):

```python
def compute_effective_class_weights(labels, num_classes, beta=0.9999, 
                                    class_frequencies=None, min_weight=2.0):
    """
    Compute effective class weights with stronger emphasis on rare classes
    
    Args:
        labels: Class labels
        num_classes: Number of classes
        beta: Re-weighting factor (higher = stronger emphasis on rare classes)
        class_frequencies: Pre-computed class frequencies (optional)
        min_weight: Minimum weight for rare classes (ensures rare classes aren't ignored)
    
    Returns:
        class_weights: Tensor of class weights [num_classes]
    """
    device = labels.device if isinstance(labels, torch.Tensor) else 'cpu'
    
    if class_frequencies is None:
        # Compute class frequencies
        unique, counts = torch.unique(labels, return_counts=True) if isinstance(labels, torch.Tensor) else \
                         np.unique(labels, return_counts=True)
        if isinstance(labels, torch.Tensor):
            class_frequencies = torch.zeros(num_classes, device=device)
            for u, c in zip(unique, counts):
                class_frequencies[u] = c.float()
        else:
            class_frequencies = np.zeros(num_classes)
            for u, c in zip(unique, counts):
                class_frequencies[u] = c
    
    if isinstance(class_frequencies, np.ndarray):
        class_frequencies = torch.tensor(class_frequencies, dtype=torch.float32, device=device)
    
    total_samples = class_frequencies.sum()
    
    # Compute effective number of samples
    # E_n = (1 - beta^n) / (1 - beta) where n is the number of samples per class
    effective_num = (1.0 - torch.pow(beta, class_frequencies)) / (1.0 - beta)
    
    # Compute class weights: inverse of effective number, normalized
    class_weights = (1.0 / effective_num) * total_samples / num_classes
    
    # Apply minimum weight to rare classes
    class_weights = torch.clamp(class_weights, min=min_weight)
    
    # Normalize so weights don't become too extreme
    class_weights = class_weights / class_weights.mean() * num_classes
    
    return class_weights
```

**Update usage** (in `meta_train`, around line 1610):

```python
# Enhanced class weights with minimum weight for rare classes
class_weights = compute_effective_class_weights(
    labels=support_y,
    num_classes=num_classes,
    beta=0.9999,  # Strong emphasis on rare classes
    min_weight=2.0  # Minimum weight ensures rare classes aren't ignored
)
```

**Expected Improvement**: +5-10% recall for rare attack types

---

### **Solution 3B: Focal Loss Enhancement (IMMEDIATE - Moderate Impact)** ⭐⭐

#### **Current Configuration**

**Location**: `config.py`, lines 170-172

```python
use_focal_loss: bool = False  # Currently disabled
focal_gamma: float = 1.552
focal_alpha: float = 0.332
```

#### **Enable and Optimize Focal Loss**

**Update config.py**:
```python
use_focal_loss: bool = True  # Enable focal loss for class imbalance
focal_gamma: float = 2.0     # Increase from 1.552 to 2.0 (focus more on hard examples)
focal_alpha: float = 0.4     # Increase from 0.332 to 0.4 (favor rare classes more)
```

**Expected Improvement**: +3-7% recall for hard/rare examples

---

### **Solution 3C: Oversampling Rare Attack Types in Support Set (IMMEDIATE - High Impact)** ⭐⭐⭐

#### **Implementation**

**Enhance `create_stratified_support_set`** (already shown in Solution 2A):

**Key Enhancement**: Ensure minimum representation of rare attack types

```python
# In create_stratified_support_set function
min_samples_per_attack_type = 20  # Minimum samples per attack type in support set

# For rare attack types (< min_samples), oversample them
for attack_type in unique_attack_types:
    type_indices = attack_indices_all[type_mask]
    
    if len(type_indices) < min_samples_per_attack_type:
        # Rare attack type: Oversample (with replacement)
        np.random.shuffle(type_indices)
        oversampled = np.random.choice(
            type_indices, 
            size=min_samples_per_attack_type, 
            replace=True  # Allow replacement for rare types
        )
        selected_attack_indices.extend(oversampled)
        logger.info(f"   🔄 Oversampled rare attack type {attack_type}: {len(type_indices)} → {min_samples_per_attack_type}")
```

**Expected Improvement**: +5-10% recall for rare attack types

---

## 📋 **Implementation Checklist**

### **Priority 1: Immediate High-Impact Changes**

- [ ] **Solution 1A**: Increase contrastive loss weight: 1.0 → 1.3
- [ ] **Solution 1A**: Increase contrastive margin: 2.0 → 2.3
- [ ] **Solution 2A**: Implement stratified support set selection
- [ ] **Solution 3A**: Enhance class weights with minimum weight (min_weight=2.0)
- [ ] **Solution 3B**: Enable focal loss (gamma=2.0, alpha=0.4)
- [ ] **Solution 3C**: Oversample rare attack types in support set

### **Priority 2: Advanced Improvements (After Priority 1)**

- [ ] **Solution 1B**: Implement adaptive contrastive loss
- [ ] **Solution 2B**: Implement multi-prototype representation (k=3-5)
- [ ] **Solution 1C**: Add triplet loss (optional, if needed)

---

## 🎯 **Expected Combined Impact**

### **After Priority 1 Changes**

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| **Attack samples closer to Attack proto** | 63% | 75-80% | +12-17% |
| **Overall Recall** | 63-70% | 75-80% | +7-15% |
| **Overall Accuracy** | 64-67% | 75-80% | +8-13% |
| **Rare Attack Recall** | ~30-40% | 60-70% | +20-35% |

### **After Priority 2 Changes (Advanced)**

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| **Attack samples closer to Attack proto** | 63% | 80-85% | +17-22% |
| **Overall Recall** | 63-70% | 80-85% | +12-22% |
| **Overall Accuracy** | 64-67% | 80-85% | +13-18% |

---

## 🚀 **Quick Start: Implement Priority 1 Now**

### **Step 1: Update config.py**

```python
# Lines 120-121: Contrastive Loss
contrastive_loss_weight: float = 1.3  # From 1.0
contrastive_margin: float = 2.3       # From 2.0

# Lines 170-172: Focal Loss
use_focal_loss: bool = True           # From False
focal_gamma: float = 2.0              # From 1.552
focal_alpha: float = 0.4              # From 0.332
```

### **Step 2: Add Stratified Support Set Function**

Copy the `create_stratified_support_set` function from Solution 2A into `main.py` (before support set creation)

### **Step 3: Update Support Set Creation**

Replace random sampling with stratified sampling (see Solution 2A)

### **Step 4: Enhance Class Weights**

Update `compute_effective_class_weights` call to include `min_weight=2.0` (see Solution 3A)

### **Step 5: Test**

Run with 15-20 rounds and monitor:
- Embedding quality (% attack samples closer to Attack proto)
- Overall recall/accuracy
- Rare attack recall

---

## ⚠️ **Important Notes**

1. **Implement Gradually**: Start with Priority 1, test, then move to Priority 2
2. **Monitor Both Metrics**: 
   - Overall performance (should improve)
   - Zero-day performance (should not degrade)
3. **Hyperparameter Tuning**: May need fine-tuning after implementation
4. **Regression Risk**: If performance degrades, revert individual changes to identify culprit

---

**Document Created**: 2025-01-21  
**Status**: Ready for Implementation

