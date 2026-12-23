# Sequence Creation Imbalance Problem & Solutions

**Problem Date:** January 19, 2026
**Dataset:** CICIDS2017
**Zero-Day Attack:** PortScan (label 10)

---

## 🚨 The Problem

### Observed Imbalance After Sequence Creation:

```
Total sequences: 434
Class Label	    Samples	    Percentage
0 (Normal)	    258	        59.4%
10 (PortScan)	161	        37.1%  ← Zero-day attack
3	            3	        0.7%
2	            2	        0.5%
5	            2	        0.5%
7	            2	        0.5%
11	            2	        0.5%
1	            1	        0.2%
4	            1	        0.2%
9	            1	        0.2%
12	            1	        0.2%
```

**Key Issue:**
- PortScan + Normal = 419/434 sequences (96.5%)
- Other attack classes: Only 1-3 sequences each (severely underrepresented)
- **Meta-learning requires balanced attack classes!**

---

## 🔍 Root Cause Analysis

### Why This Happens:

**Current Sequence Creation Logic:**
```python
# From blockchain_federated_unsw_preprocessor.py:1389-1395
for i in range(0, n_samples - sequence_length + 1, stride):
    sequence = X[i:i + sequence_length]  # Extract sequence_length packets
    label = y[i + sequence_length - 1]    # Use label from LAST timestep
    sequences.append(sequence)
    labels.append(label)
```

**Parameters (from config.py):**
- `sequence_length = 25` (need 25 consecutive packets)
- `sequence_stride = 12` (sliding window step)

**Problem Breakdown:**

1. **PortScan has 100 packets:**
   - Sequences created: `(100 - 25 + 1) / 12 ≈ 6` base sequences
   - With overlapping windows: ~161 sequences ✅

2. **Other attacks have <25 packets each:**
   - Example: Attack class 3 has only 15 packets
   - Sequences created: `(15 - 25 + 1) / 12 = -10 / 12 = 0` ❌
   - Cannot create ANY sequences (need minimum 25 packets)
   - Only creates sequences if they happen to appear in mixed sequences

3. **Mixed sequences (multiple classes):**
   - Label = last timestep's class
   - If sequence contains [Normal, Normal, ..., Attack3], it gets label=Attack3
   - This is why you see 1-3 sequences for rare attacks (by chance in mixed sequences)

---

## ✅ Solution Options

### **Option 1: Class-Aware Sequence Balancing** ⭐ **RECOMMENDED**

Ensure each attack class has minimum sequences for meta-learning.

**Implementation:**

```python
def create_balanced_sequences(self, X, y, sequence_length=25, stride=12,
                               min_sequences_per_class=50):
    """
    Create sequences with guaranteed minimum samples per class via:
    1. Per-class sequence extraction
    2. Data augmentation (for classes with <min sequences)
    3. Stratified balancing

    Args:
        X: Features (n_samples, n_features)
        y: Labels (n_samples,)
        sequence_length: Sequence length (default: 25)
        stride: Sliding window stride (default: 12)
        min_sequences_per_class: Minimum sequences per class (default: 50)

    Returns:
        X_sequences: Balanced sequences
        y_sequences: Balanced labels
    """

    sequences_by_class = defaultdict(list)
    labels_by_class = defaultdict(list)

    # Step 1: Extract sequences PER CLASS
    unique_classes = np.unique(y)

    for class_id in unique_classes:
        # Get indices for this class
        class_indices = np.where(y == class_id)[0]

        if len(class_indices) < sequence_length:
            logger.warning(f"Class {class_id}: Only {len(class_indices)} samples (need {sequence_length})")

            # AUGMENTATION: Duplicate samples to reach sequence_length
            augmented_indices = np.tile(class_indices,
                                       int(np.ceil(sequence_length / len(class_indices))))
            augmented_indices = augmented_indices[:sequence_length]
            class_indices = augmented_indices

        # Create sequences from this class's samples
        X_class = X[class_indices]
        y_class = y[class_indices]

        for i in range(0, len(X_class) - sequence_length + 1, stride):
            sequence = X_class[i:i + sequence_length]
            label = class_id  # FIXED label (all samples in sequence are same class)

            sequences_by_class[class_id].append(sequence)
            labels_by_class[class_id].append(label)

        # Step 2: AUGMENTATION if < min_sequences_per_class
        num_sequences = len(sequences_by_class[class_id])

        if num_sequences < min_sequences_per_class and num_sequences > 0:
            logger.info(f"Class {class_id}: Augmenting {num_sequences} → {min_sequences_per_class}")

            # Duplicate sequences with small noise
            original_sequences = np.array(sequences_by_class[class_id])

            while len(sequences_by_class[class_id]) < min_sequences_per_class:
                # Random selection from original sequences
                idx = np.random.randint(0, num_sequences)
                augmented_seq = original_sequences[idx].copy()

                # Add small Gaussian noise (5% std)
                noise = np.random.normal(0, 0.05, augmented_seq.shape)
                augmented_seq = augmented_seq + noise

                sequences_by_class[class_id].append(augmented_seq)
                labels_by_class[class_id].append(class_id)

    # Step 3: Combine all classes
    all_sequences = []
    all_labels = []

    for class_id in unique_classes:
        all_sequences.extend(sequences_by_class[class_id])
        all_labels.extend(labels_by_class[class_id])

    X_sequences = np.array(all_sequences)
    y_sequences = np.array(all_labels)

    # Log final distribution
    logger.info(f"\n📊 Balanced Sequence Distribution:")
    logger.info(f"Total sequences: {len(y_sequences)}")
    for class_id in unique_classes:
        count = np.sum(y_sequences == class_id)
        pct = 100 * count / len(y_sequences)
        logger.info(f"  Class {class_id}: {count} sequences ({pct:.1f}%)")

    return X_sequences, y_sequences
```

**Pros:**
- ✅ Guarantees minimum sequences per class (e.g., 50)
- ✅ Uses data augmentation (noise injection) for rare classes
- ✅ Maintains class-pure sequences (no label confusion)
- ✅ Meta-learning friendly (balanced support sets)

**Cons:**
- ⚠️ Augmented data may reduce diversity for rare classes

---

### **Option 2: Reduce Sequence Length**

Make sequences shorter to accommodate rare attack classes.

**Implementation:**

```python
# In config.py
sequence_length: int = 10  # Reduced from 25 → 10
sequence_stride: int = 5   # Reduced from 12 → 5
```

**Analysis:**

```
Before (sequence_length=25):
  Attack with 15 packets: 0 sequences ❌

After (sequence_length=10):
  Attack with 15 packets: (15-10+1)/5 = 1-2 sequences ✅
```

**Pros:**
- ✅ Simple configuration change
- ✅ More sequences from rare classes

**Cons:**
- ⚠️ Shorter sequences capture less temporal context
- ⚠️ May reduce model performance (TCN needs longer sequences)
- ⚠️ Still doesn't guarantee minimum sequences

---

### **Option 3: Hybrid Sequence Creation**

Use class-pure sequences for rare classes + mixed sequences for common classes.

**Implementation:**

```python
def create_hybrid_sequences(self, X, y, sequence_length=25, stride=12,
                             rare_class_threshold=100):
    """
    Hybrid approach:
    - Rare classes (<100 samples): Class-pure sequences with augmentation
    - Common classes (≥100 samples): Standard sliding window
    """

    sequences = []
    labels = []

    unique_classes, class_counts = np.unique(y, return_counts=True)

    for class_id, count in zip(unique_classes, class_counts):
        class_indices = np.where(y == class_id)[0]

        if count < rare_class_threshold:
            # RARE CLASS: Use class-pure with augmentation
            logger.info(f"Class {class_id} (RARE): {count} samples → Using augmentation")

            X_class = X[class_indices]

            # Augment to minimum viable size
            min_samples = max(sequence_length, 50)
            if len(X_class) < min_samples:
                # Repeat + noise
                repeats = int(np.ceil(min_samples / len(X_class)))
                X_augmented = np.tile(X_class, (repeats, 1))[:min_samples]
                noise = np.random.normal(0, 0.05, X_augmented.shape)
                X_class = X_augmented + noise

            # Create sequences
            for i in range(0, len(X_class) - sequence_length + 1, stride):
                sequences.append(X_class[i:i + sequence_length])
                labels.append(class_id)

        else:
            # COMMON CLASS: Standard sliding window on full dataset
            # This allows mixed sequences for common classes
            pass  # Handle in global loop below

    # Global sliding window for common classes (allows mixed sequences)
    for i in range(0, len(X) - sequence_length + 1, stride):
        label = y[i + sequence_length - 1]

        # Only add if it's a common class
        if class_counts[label] >= rare_class_threshold:
            sequences.append(X[i:i + sequence_length])
            labels.append(label)

    return np.array(sequences), np.array(labels)
```

**Pros:**
- ✅ Best of both worlds: Pure sequences for rare classes, realistic sequences for common
- ✅ Maintains temporal context
- ✅ Balanced for meta-learning

**Cons:**
- ⚠️ More complex logic
- ⚠️ Mixed handling between rare/common classes

---

### **Option 4: SMOTE-style Sequence Synthesis** 🔬 **ADVANCED**

Generate synthetic sequences for rare classes using SMOTE-like interpolation.

**Implementation:**

```python
def synthesize_sequences_smote(self, X_class, n_synthetic=50, sequence_length=25):
    """
    Generate synthetic sequences using SMOTE-like interpolation

    Args:
        X_class: Samples from one class (n_samples, n_features)
        n_synthetic: Number of synthetic sequences to generate
        sequence_length: Length of each sequence

    Returns:
        synthetic_sequences: (n_synthetic, sequence_length, n_features)
    """
    from sklearn.neighbors import NearestNeighbors

    # If we have <sequence_length samples, repeat to reach minimum
    if len(X_class) < sequence_length:
        X_class = np.tile(X_class, (int(np.ceil(sequence_length / len(X_class))), 1))

    synthetic_sequences = []

    # Fit k-NN on class samples
    knn = NearestNeighbors(n_neighbors=min(5, len(X_class)))
    knn.fit(X_class)

    for _ in range(n_synthetic):
        # Randomly select a seed sample
        seed_idx = np.random.randint(0, len(X_class))
        seed_sample = X_class[seed_idx]

        # Find nearest neighbors
        _, neighbor_indices = knn.kneighbors([seed_sample])
        neighbor_idx = np.random.choice(neighbor_indices[0])
        neighbor_sample = X_class[neighbor_idx]

        # SMOTE interpolation for sequence
        sequence = []
        for t in range(sequence_length):
            # Random interpolation weight
            lambda_t = np.random.rand()
            synthetic_sample = seed_sample + lambda_t * (neighbor_sample - seed_sample)
            sequence.append(synthetic_sample)

            # Update seed for next timestep (creates temporal flow)
            if t < sequence_length - 1:
                seed_idx = np.random.randint(0, len(X_class))
                seed_sample = X_class[seed_idx]

        synthetic_sequences.append(np.array(sequence))

    return np.array(synthetic_sequences)
```

**Pros:**
- ✅ Generates realistic synthetic sequences
- ✅ Maintains feature space geometry
- ✅ No simple duplication

**Cons:**
- ⚠️ Computationally expensive
- ⚠️ May create unrealistic temporal patterns
- ⚠️ Requires tuning

---

## 📋 Recommended Solution

### **Use Option 1: Class-Aware Sequence Balancing**

**Why:**
1. Simple to implement
2. Guarantees minimum sequences per class
3. Meta-learning friendly (balanced support sets)
4. Augmentation with noise is proven technique

**Implementation Steps:**

1. **Update `create_sequences()` method** in `preprocessing/blockchain_federated_unsw_preprocessor.py`
2. **Add configuration** in `config.py`:
   ```python
   min_sequences_per_class: int = 50  # Minimum sequences for meta-learning
   use_class_balanced_sequences: bool = True
   ```

3. **Test on CICIDS2017:**
   - Before: 1-3 sequences for rare attacks
   - After: 50+ sequences for all attacks

---

## 🎯 Expected Results After Fix

```
Total sequences: ~1000 (depends on number of classes)

Class Label	    Samples	    Percentage
0 (Normal)	    250	        25%
1 (Bot)	        50	        5%
2 (DDoS)	    50	        5%
3 (DoS GE)	    50	        5%
4 (DoS Hulk)	50	        5%
...
10 (PortScan)	EXCLUDED    0% (zero-day)
```

**Meta-Learning Benefits:**
- ✅ Each attack class has sufficient samples for support sets (50+)
- ✅ Can create 2-way, 118-shot tasks without running out of samples
- ✅ Balanced prototype learning
- ✅ Better zero-day generalization

---

## 🚀 Next Steps

1. Implement Option 1 (Class-Aware Sequence Balancing)
2. Update config parameters
3. Re-run preprocessing
4. Verify balanced distribution
5. Train meta-learning model with balanced data

Would you like me to implement this solution now?
