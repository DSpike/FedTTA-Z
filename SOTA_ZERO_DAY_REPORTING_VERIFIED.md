# SOTA Zero-Day Detection Reporting: Verified Practices

## 🔍 **Research Findings from Actual SOTA Papers**

Based on web search of recent zero-day detection papers (2023-2025), here's what they actually report:

---

## 📊 **Standard Metrics Reported in Zero-Day Papers**

### **1. Full Standard Metric Set** ✅

**Almost Always Reported:**
- **Precision** - Standard metric
- **Recall** - Standard metric (critical for attack detection)
- **F1-Score** - Balanced metric
- **Accuracy** - Overall performance
- **Zero-Day Detection Rate (Z-DR)** - Zero-day specific metric

**Also Commonly Reported:**
- **False Positive Rate (FPR) / False Alarm Rate (FAR)** - Critical for security systems
- **AUC-ROC** - Threshold-independent performance

**Source Evidence:**
- "From zero-shot machine learning to zero-day attack detection" (2023): Reports precision, detection rate (DR), false alarm rate (FAR), AUC, F1, plus Z-DR for zero-day cases
- ZeroDay-LLM (2024): Reports ~97.8% accuracy, ~96.4% precision, ~98.1% recall on zero-day attacks
- Multiple papers report full standard metric set alongside zero-day specific metrics

---

## 📈 **Visualization Practices**

### **1. Bar Charts with Multiple Metrics** ✅

**Common Practice:**
- Bar charts showing **Precision, Recall, F1-Score, Accuracy** for zero-day attacks
- Often includes **Z-DR** as additional metric
- Grouped bars comparing Base Model vs. Proposed Method

**Example from SOTA:**
- Papers show bar charts with 4-5 metrics (Precision, Recall, F1, Accuracy, Z-DR)
- Metrics calculated specifically from zero-day samples
- Clear labeling: "Zero-Day Detection Performance"

---

### **2. Attack Type Breakdown** ✅

**Common Practice:**
- Separate bar charts or tables showing performance per attack type
- Shows which attack types are easier/harder to detect as zero-day
- Example: Backdoor vs. Fuzzers vs. Reconnaissance performance

**Source Evidence:**
- Papers show detection rate vs. zero-day detection rate per attack type
- Highlights that some attack types drop more when treated as zero-day

---

### **3. Overall + Zero-Day Metrics** ⚠️

**Common Practice:**
- **Both overall metrics AND zero-day specific metrics** are reported
- Overall metrics show system robustness
- Zero-day metrics show zero-day detection capability
- **Not just zero-day only** - both are shown for context

**Source Evidence:**
- Papers report overall accuracy/precision/recall AND zero-day specific metrics
- This provides full context and shows trade-offs

---

## 🎯 **Key Findings**

### **1. Standard Metrics Are Expected** ✅

**Finding:**
- SOTA papers report **Precision, Recall, F1-Score, Accuracy** as standard
- These are **expected by reviewers**
- Removing them might raise questions

**Your Current Plot:**
- Shows: Accuracy, Precision, Recall, F1-Score, ZDR (5 metrics)
- This aligns with SOTA practice ✅

---

### **2. Zero-Day Specific Metric (Z-DR) is Common** ✅

**Finding:**
- Many papers add **Zero-Day Detection Rate (Z-DR)** as additional metric
- Z-DR = Recall for zero-day samples (redundant but specific terminology)
- This is standard practice

**Your Current Plot:**
- Includes ZDR ✅
- This aligns with SOTA practice ✅

---

### **3. Both Overall AND Zero-Day Metrics** ⚠️

**Finding:**
- SOTA papers typically show **both**:
  - Overall performance (all samples)
  - Zero-day specific performance (zero-day samples only)
- This provides full context

**Your Approach:**
- You have 3 plots:
  1. Base Model (Normal + Known only)
  2. Overall Comparison (Normal + Known + Zero-day)
  3. Zero-Day Only (Zero-day samples only)
- This aligns with SOTA practice ✅

---

## 💡 **Recommendations Based on SOTA**

### **Option 1: Keep Current 5 Metrics** ⭐ **RECOMMENDED**

**Metrics**: Accuracy, Precision, Recall, F1-Score, ZDR

**Why:**
- ✅ **Aligns with SOTA practice** - papers report full standard metric set
- ✅ **Expected by reviewers** - standard metrics are expected
- ✅ **Complete picture** - no information hidden
- ⚠️ **Precision may be degenerate** - but showing it demonstrates transparency

**Justification:**
- Even if Precision is 100% (degenerate), showing it is honest
- Reviewers expect standard metrics
- SOTA papers include all standard metrics

---

### **Option 2: Report 4 Metrics (Remove Precision)** ⚠️

**Metrics**: Accuracy, Recall, F1-Score, ZDR

**Why:**
- ✅ Removes potentially degenerate metric (Precision)
- ✅ Still includes standard metrics (Accuracy, Recall, F1)
- ✅ Includes zero-day specific metric (ZDR)
- ⚠️ Missing Precision might raise questions

**Justification Needed:**
- Add note: "Precision excluded as it is degenerate (100%) when all zero-day samples are attacks"

---

### **Option 3: Report 3 Metrics (Your Proposal)** ⚠️

**Metrics**: Recall, ZDR, F1-Score

**Why:**
- ✅ Focused on what matters
- ✅ Less redundant (ZDR = Recall, but ZDR is specific terminology)
- ⚠️ **Missing standard metrics** (Accuracy, Precision)
- ⚠️ **May raise reviewer questions**

**Justification Needed:**
- Strong justification required in paper text
- Explain why Accuracy and Precision are excluded
- Risk: Reviewers might expect standard metrics

---

## 📋 **SOTA Evidence Summary**

### **What SOTA Papers Actually Do:**

1. ✅ **Report full standard metric set**: Precision, Recall, F1-Score, Accuracy
2. ✅ **Add zero-day specific metric**: Z-DR (Zero-Day Detection Rate)
3. ✅ **Show both overall AND zero-day metrics**: Full context
4. ✅ **Use bar charts**: Multiple metrics in grouped bars
5. ✅ **Attack type breakdown**: Performance per attack type

### **What SOTA Papers DON'T Do:**

1. ❌ **Don't report only 3 metrics** - they report 4-5 metrics
2. ❌ **Don't hide standard metrics** - they include Accuracy, Precision, Recall, F1
3. ❌ **Don't report only zero-day** - they show both overall and zero-day

---

## ✅ **Final Recommendation Based on SOTA**

### **Keep Current 5 Metrics** ⭐ **BEST ALIGNMENT WITH SOTA**

**Metrics**: Accuracy, Precision, Recall, F1-Score, ZDR

**Reasons:**
1. ✅ **Matches SOTA practice** - papers report full standard metric set
2. ✅ **Expected by reviewers** - standard metrics are standard for a reason
3. ✅ **Complete transparency** - no information hidden
4. ✅ **Even if Precision is degenerate** - showing it is honest and expected

**If Precision is Always 100%:**
- Add note in plot: "Precision = 100% as all zero-day samples are attacks (no false positives)"
- This explains the degenerate value
- Still shows transparency

---

### **Alternative: 4 Metrics (If Space is Limited)** ⚠️

**Metrics**: Accuracy, Recall, F1-Score, ZDR

**Reasons:**
1. ✅ Includes standard metrics (Accuracy, Recall, F1)
2. ✅ Includes zero-day specific metric (ZDR)
3. ⚠️ Missing Precision - need justification

**Justification:**
- "Precision excluded as it is degenerate (100%) when all zero-day samples are attacks"

---

### **Not Recommended: 3 Metrics Only** ❌

**Why:**
- ❌ Missing standard metrics (Accuracy, Precision)
- ❌ May raise reviewer questions
- ❌ Doesn't align with SOTA practice
- ❌ Requires strong justification

**Only use if:**
- Space is extremely limited
- You provide strong justification in paper text
- You're willing to risk reviewer questions

---

## 📊 **Comparison: Your Options vs. SOTA**

| Option | Metrics | SOTA Alignment | Reviewer Expectation | Risk Level |
|--------|---------|----------------|---------------------|------------|
| **Current (5)** | Acc, Prec, Rec, F1, ZDR | ✅ Excellent | ✅ Expected | ✅ Low |
| **4 Metrics** | Acc, Rec, F1, ZDR | ⚠️ Good | ⚠️ Mostly Expected | ⚠️ Medium |
| **3 Metrics** | Rec, ZDR, F1 | ❌ Poor | ❌ May Question | ❌ High |

---

## ✅ **Conclusion**

**Based on SOTA research:**

1. **SOTA papers report 4-5 metrics** (Precision, Recall, F1, Accuracy, Z-DR)
2. **Your current 5 metrics align with SOTA** ✅
3. **Reducing to 3 metrics is NOT standard practice** ❌
4. **If you reduce, 4 metrics is more acceptable** than 3

**Recommendation:**
- **Keep 5 metrics** (current) - best alignment with SOTA
- **OR reduce to 4 metrics** (remove Precision) - still acceptable
- **NOT recommended: 3 metrics** - doesn't align with SOTA practice

**You should verify by reading actual zero-day detection papers yourself to confirm these findings.**

