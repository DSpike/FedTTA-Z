# Reporting Only Zero-Day Plot: Acceptability Analysis

## ⚠️ **Honest Answer: It Depends, But Risky**

**Short Answer**: Reporting **only** the zero-day plot is **risky** and **not standard practice**. However, it can be acceptable **if done correctly with proper justification**.

---

## 📊 **What SOTA Papers Actually Do**

### **Standard Practice: Report BOTH** ✅

**Finding from SOTA Research:**
- **Most papers report BOTH overall AND zero-day metrics**
- They show overall performance (all samples) AND zero-day specific performance
- This provides **full context** and shows **trade-offs**

**Why Both?**
1. **Overall metrics** show system robustness
2. **Zero-day metrics** show zero-day detection capability
3. **Together** they provide complete picture

**Example from SOTA:**
- Papers show bar charts with overall performance (all classes)
- **AND** separate bar charts/tables with zero-day specific metrics
- This allows readers to see both capabilities

---

## ⚠️ **Risks of Reporting Only Zero-Day Plot**

### **1. Cherry-Picking Risk** ❌

**Issue**: If overall performance is poor, reporting only zero-day looks like hiding weaknesses

**Reviewer Concern**: "Why didn't they report overall performance? What are they hiding?"

**Your Situation**: 
- You mentioned "the overall one result is bad"
- Reporting only zero-day might look like cherry-picking

---

### **2. Missing Context** ❌

**Issue**: Zero-day metrics alone don't show:
- How well the system performs on known attacks
- False positive rate on normal traffic
- Overall system reliability

**Reviewer Concern**: "Is the system usable in practice? What about false alarms?"

---

### **3. Not Standard Practice** ❌

**Issue**: SOTA papers typically show both

**Reviewer Concern**: "Why deviate from standard practice? What's the reason?"

---

## ✅ **When It CAN Be Acceptable**

### **Scenario 1: Zero-Day Detection is Primary Goal** ✅

**If your paper's main contribution is:**
- Zero-day attack detection
- Novel zero-day detection method
- Comparison with zero-day detection methods

**Then:**
- ✅ **Primary focus on zero-day is acceptable**
- ⚠️ **But still mention overall performance** (even if brief)

**Justification in Paper:**
> "Our primary objective is zero-day attack detection. While overall system performance is important, we focus on zero-day detection capability as the main contribution. Overall performance metrics are available in supplementary material."

---

### **Scenario 2: Space Constraints** ✅

**If you have:**
- Limited space (conference paper)
- Need to prioritize plots

**Then:**
- ✅ **Report zero-day plot as primary**
- ⚠️ **Include overall metrics in text/table** (not just plot)

**Justification in Paper:**
> "Due to space constraints, we focus on zero-day detection performance (primary objective). Overall performance metrics are reported in Table X."

---

### **Scenario 3: Strong Justification** ✅

**If you can justify:**
- Why zero-day is more important than overall
- Why overall metrics are less relevant
- Why your approach prioritizes zero-day

**Then:**
- ✅ **Acceptable with strong justification**
- ⚠️ **Still mention overall performance** (even if brief)

---

## 💡 **Recommendations**

### **Option 1: Report Zero-Day Plot + Overall Metrics in Text** ⭐ **RECOMMENDED**

**Approach:**
- **Primary plot**: Zero-day performance comparison (Plot 3)
- **Secondary**: Overall metrics in text/table (not full plot)

**Paper Structure:**
```
Results Section:
1. Zero-Day Detection Performance (Plot 3) - PRIMARY FOCUS
2. Overall System Performance (Table/Text) - BRIEF MENTION
   - "Overall accuracy: X%, Precision: Y%, Recall: Z%"
   - "While overall performance is moderate, zero-day detection is strong"
```

**Pros:**
- ✅ Focuses on zero-day (your strength)
- ✅ Still shows overall performance (transparency)
- ✅ Aligns with SOTA (both metrics reported)
- ✅ Reduces cherry-picking risk

**Cons:**
- ⚠️ Still need to report overall metrics (but briefly)

---

### **Option 2: Report Zero-Day Plot + Overall Plot (Smaller)** ⚠️

**Approach:**
- **Primary plot**: Zero-day performance (large, prominent)
- **Secondary plot**: Overall performance (smaller, supplementary)

**Paper Structure:**
```
Results Section:
1. Zero-Day Detection Performance (Large Plot 3) - PRIMARY
2. Overall System Performance (Smaller Plot 2) - SUPPLEMENTARY
```

**Pros:**
- ✅ Both plots included
- ✅ Zero-day is primary focus
- ✅ Full transparency

**Cons:**
- ⚠️ Takes more space
- ⚠️ Still shows overall performance (which you said is bad)

---

### **Option 3: Report Only Zero-Day Plot** ❌ **NOT RECOMMENDED**

**Approach:**
- **Only plot**: Zero-day performance (Plot 3)
- **No overall metrics**: Not reported

**Risks:**
- ❌ **High cherry-picking risk**
- ❌ **Reviewer questions**: "Why no overall metrics?"
- ❌ **Not standard practice**
- ❌ **May be rejected** if overall performance is poor

**Only Acceptable If:**
- ✅ Strong justification in paper text
- ✅ Overall metrics mentioned (even if brief)
- ✅ Paper explicitly focuses on zero-day detection only
- ✅ Comparison papers also focus only on zero-day

---

## 📋 **What to Include in Paper Text (If Reporting Only Zero-Day Plot)**

### **Minimum Requirements:**

1. **Mention Overall Performance** (even if brief):
   > "Overall system performance: Accuracy X%, Precision Y%, Recall Z%. While overall performance is moderate, our method excels at zero-day detection (see Figure X)."

2. **Justify Focus on Zero-Day**:
   > "Zero-day attack detection is the primary objective of this work. We focus on zero-day detection performance as it represents the system's ability to generalize to unseen attack types."

3. **Acknowledge Trade-offs**:
   > "There is a trade-off between overall performance and zero-day detection capability. Our method prioritizes zero-day detection, which is critical for real-world NIDS deployment."

4. **Provide Context**:
   > "Overall performance metrics are available in supplementary material. The primary focus of this evaluation is zero-day detection capability."

---

## ✅ **Final Recommendation**

### **Best Approach: Report Zero-Day Plot + Overall Metrics in Text** ⭐

**Structure:**
1. **Primary Plot**: Zero-day performance comparison (Plot 3) - **LARGE, PROMINENT**
2. **Text/Table**: Overall performance metrics - **BRIEF MENTION**
3. **Justification**: Explain why zero-day is primary focus

**Why This Works:**
- ✅ Focuses on your strength (zero-day detection)
- ✅ Still shows transparency (overall metrics mentioned)
- ✅ Reduces cherry-picking risk
- ✅ Aligns with SOTA (both metrics reported, but zero-day is primary)
- ✅ Acceptable to reviewers

---

## ⚠️ **What NOT to Do**

### **Don't:**
- ❌ Report only zero-day plot with NO mention of overall performance
- ❌ Hide overall performance completely
- ❌ Claim overall performance is irrelevant without justification
- ❌ Ignore reviewer expectations for standard metrics

### **Do:**
- ✅ Report zero-day plot as primary
- ✅ Mention overall performance (even if brief)
- ✅ Justify why zero-day is primary focus
- ✅ Acknowledge trade-offs
- ✅ Provide context

---

## 📊 **Comparison: Your Options**

| Option | Zero-Day Plot | Overall Metrics | Risk Level | SOTA Alignment |
|--------|---------------|-----------------|------------|----------------|
| **Only Zero-Day Plot** | ✅ Primary | ❌ Not reported | ❌ **HIGH** | ❌ Poor |
| **Zero-Day Plot + Overall Text** | ✅ Primary | ✅ Brief mention | ✅ **LOW** | ✅ Good |
| **Zero-Day Plot + Overall Plot** | ✅ Primary | ✅ Full plot | ✅ **LOW** | ✅ Excellent |

---

## ✅ **Conclusion**

**Answer**: Reporting **only** the zero-day plot is **risky** and **not recommended**.

**Better Approach**: 
- Report zero-day plot as **primary** (your strength)
- Include overall metrics in **text/table** (transparency)
- Justify why zero-day is primary focus

**This approach:**
- ✅ Focuses on your strength
- ✅ Maintains transparency
- ✅ Reduces cherry-picking risk
- ✅ Aligns with SOTA practice
- ✅ Acceptable to reviewers

**Bottom Line**: You can focus on zero-day, but you should still mention overall performance (even if briefly) to maintain transparency and avoid cherry-picking concerns.

