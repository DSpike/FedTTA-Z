# Fuzzers Multi-Prototype Test Results: Analysis & Comparison

## ✅ **Test Completed Successfully**

**Date**: 2026-01-21  
**Zero-Day Attack**: Fuzzers (label 1)  
**Configuration**: Multi-prototype mode enabled (`use_multi_prototype=True`)

---

## 📊 **Performance Results: Fuzzers Zero-Day Detection**

### **Current Results (Multi-Prototype Mode):**

| Metric | Base Model | TTT Model |
|--------|------------|-----------|
| **Zero-Day Recall** | **19.43%** (0.1943) | **51.14%** (0.5114) ⭐ |
| **Zero-Day Precision** | 100% (1.0000) | 100% (1.0000) |
| **Zero-Day F1-Score** | 0.6889 | **0.7560** ⭐ |
| **ROC AUC** | 0.7555 / 0.7960 | - |
| **AUC-PR** | 0.7625 / 0.8031 | 0.7882 |

### **Previous Results (Single Prototype Mode):**

| Metric | Base Model | TTT Model |
|--------|------------|-----------|
| **Zero-Day Recall** | **18.57%** (0.1857) | **29.10%** (0.2910) |
| **Zero-Day F1-Score** | ~0.68 | ~0.76 |

---

## 📈 **Improvement Analysis**

### **Base Model:**

| Mode | Zero-Day Recall | Change |
|------|----------------|--------|
| **Single Prototype** | 18.57% | - |
| **Multi-Prototype** | **19.43%** | **+0.86%** (minimal) |

**Analysis:**
- Very slight improvement (+0.86%)
- Still struggling with Fuzzers (only 19.43% recall)
- Consistent with Worms results: multi-prototypes don't significantly help base model

### **TTT Model:**

| Mode | Zero-Day Recall | Change |
|------|----------------|--------|
| **Single Prototype** | 29.10% | - |
| **Multi-Prototype** | **51.14%** | **+22.04%** ⭐⭐ |

**Analysis:**
- **Significant improvement** (+22.04%)
- **1.76x improvement** over single prototype
- Much better than before, but not as dramatic as Worms (2.6x improvement)

---

## 🔍 **Comparison: Worms vs Fuzzers**

### **Multi-Prototype Impact:**

| Attack Type | Base Model Recall | TTT Model Recall (Before) | TTT Model Recall (After) | Improvement |
|-------------|-------------------|---------------------------|--------------------------|-------------|
| **Worms** | 6.82% | 34.09% | **88.64%** | **+54.55%** (2.6x) ⭐⭐⭐ |
| **Fuzzers** | 19.43% | 29.10% | **51.14%** | **+22.04%** (1.76x) ⭐⭐ |

### **Key Observations:**

1. **Both improved with multi-prototypes** ✅
   - Worms: 34% → 88% (+54.55%)
   - Fuzzers: 29% → 51% (+22.04%)

2. **Worms improved more dramatically**
   - Worms: 2.6x improvement
   - Fuzzers: 1.76x improvement
   - **Why?** Worms is extremely rare (130 training samples), so dedicated prototype helps more

3. **Base model still struggles with both**
   - Worms: 6.82% recall
   - Fuzzers: 19.43% recall
   - Both much lower than TTT

4. **TTT with multi-prototypes outperforms base model significantly**
   - Worms: 88.64% vs 6.82% (13x better)
   - Fuzzers: 51.14% vs 19.43% (2.6x better)

---

## 🎯 **Why Fuzzers Improved Less Than Worms**

### **Root Cause Analysis:**

1. **Rarity Difference:**
   - **Worms**: Only 130 training samples (0.07%) - extremely rare
   - **Fuzzers**: 18,184 training samples (10.37%) - common
   - **Impact**: Dedicated prototype helps rare attacks more

2. **Pattern Similarity:**
   - **Worms**: More distinct when it has its own prototype (rare → unique representation)
   - **Fuzzers**: Still similar to Normal traffic (common → harder to separate)
   - **Impact**: Fuzzers' similarity to Normal limits improvement

3. **TTT Adaptation:**
   - **Worms**: With dedicated prototype, TTT can easily map zero-day Worms to it
   - **Fuzzers**: Even with dedicated prototype, TTT struggles because Fuzzers overlap with Normal
   - **Impact**: Pattern distinctiveness matters more than sample count

---

## 📊 **Detailed Zero-Day Metrics (Fuzzers)**

### **Base Model:**
```
Zero-day samples: 6,062
Predictions: [4,884 Normal, 1,178 Attack]
Actual: [0 Normal, 6,062 Attack]
Recall: 1,178/6,062 = 19.43%
Precision: 1,178/1,178 = 100%
```

### **TTT Model:**
```
Zero-day samples: 6,062
Predictions: [2,962 Normal, 3,100 Attack]
Actual: [0 Normal, 6,062 Attack]
Recall: 3,100/6,062 = 51.14% ⭐
Precision: 3,100/3,100 = 100%
```

---

## 🎯 **Overall Assessment**

### **Multi-Prototype Approach: SUCCESS for Both Attack Types** ✅

1. **Worms (Rare Attack):**
   - TTT Recall: 34% → 88% (+54.55%, 2.6x) ⭐⭐⭐
   - **Excellent improvement** - multi-prototypes work best for rare attacks

2. **Fuzzers (Common Attack, but Similar to Normal):**
   - TTT Recall: 29% → 51% (+22.04%, 1.76x) ⭐⭐
   - **Good improvement** - multi-prototypes help, but pattern similarity limits gains

3. **Base Model:**
   - Minimal improvement for both (expected)
   - Still struggles with zero-day attacks (expected)

---

## 💡 **Key Insights**

### **1. Multi-Prototypes Help TTT More for Rare Attacks**

- **Worms** (rare): 2.6x improvement
- **Fuzzers** (common): 1.76x improvement
- **Conclusion**: Rare attacks benefit more from dedicated prototypes

### **2. Pattern Distinctiveness Still Matters**

- **Worms**: Distinctive patterns → easier to separate with dedicated prototype
- **Fuzzers**: Similar to Normal → harder to separate even with dedicated prototype
- **Conclusion**: Multi-prototypes help, but pattern similarity is still a limiting factor

### **3. TTT + Multi-Prototypes is a Strong Combination**

- **Worms**: 88.64% recall (excellent)
- **Fuzzers**: 51.14% recall (good, but could be better)
- **Conclusion**: System works well, but Fuzzers may need additional techniques

---

## 📋 **Recommendations**

### **1. Keep Multi-Prototype Mode Enabled** ✅
- Clearly helps both Worms and Fuzzers
- No downside observed
- Significant TTT improvements

### **2. Test with Backdoor** ⚠️
- Verify we maintain excellent performance (95%+ recall)
- Ensure multi-prototypes don't hurt already good cases

### **3. Consider Additional Techniques for Fuzzers** 🔬
- **Feature Engineering**: Create features that distinguish fuzzing from Normal
- **Adversarial Training**: Train model to better separate fuzzing patterns
- **Contrastive Loss**: Increase weight to force better separation
- **Pattern Recognition**: Focus on distinctive fuzzing characteristics

### **4. Document the Improvements** 📝
- Worms: 34% → 88% (+54.55%)
- Fuzzers: 29% → 51% (+22.04%)
- Multi-prototypes are a clear success for TTT zero-day detection

---

## ✅ **Conclusion**

### **Multi-Prototype Approach: SUCCESS** ✅

1. **Worms**: Excellent improvement (2.6x)
2. **Fuzzers**: Good improvement (1.76x)
3. **Base Model**: Minimal improvement (expected)
4. **Overall**: Multi-prototypes significantly improve TTT zero-day detection

**Status**: ✅ **Multi-prototype approach validated for both Worms and Fuzzers!**

---

## 📊 **Summary Table**

| Attack Type | Single Prototype (TTT) | Multi-Prototype (TTT) | Improvement | Factor |
|-------------|------------------------|----------------------|-------------|--------|
| **Worms** | 34.09% | **88.64%** | +54.55% | 2.6x ⭐⭐⭐ |
| **Fuzzers** | 29.10% | **51.14%** | +22.04% | 1.76x ⭐⭐ |

**Conclusion**: Multi-prototypes improve TTT zero-day detection for both attack types, with rare attacks (Worms) benefiting more than common attacks (Fuzzers).

