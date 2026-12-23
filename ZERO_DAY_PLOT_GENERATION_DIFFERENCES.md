# Zero-Day Plot Generation: GitHub vs Current Version Differences

## 🔍 **Key Differences**

### **1. GitHub Version (Simple Approach)**
```python
# Zero-day specific performance comparison
if 'zero_day_only' in base_results and 'zero_day_only' in adapted_results:
    zero_day_plot_path = self.visualizer.plot_zero_day_performance_comparison(
        base_results, adapted_results
    )
    if zero_day_plot_path:
        plot_paths['zero_day_performance_comparison'] = zero_day_plot_path
        logger.info("✅ Zero-day specific performance comparison completed")
    else:
        logger.warning("⚠️ Zero-day performance comparison plot generation skipped (insufficient data)")
else:
    logger.warning("⚠️ Zero-day specific metrics not found - skipping zero-day comparison plot")
```

**Characteristics:**
- Uses `base_results` and `adapted_results` directly from `evaluation_results`
- Simple conditional check: `if 'zero_day_only' in base_results and 'zero_day_only' in adapted_results:`
- If keys exist, calls plot function
- If keys don't exist, skips plot

---

### **2. Current Version (Complex Approach with Fair Comparison Fix)**

**Location:** Lines 4288-4360 in `main.py`

**Key Changes:**
1. **Uses separate variables for zero-day plot:**
   - `base_results_for_zeroday_plot` (from `base_evaluation_results_with_zeroday`)
   - `adapted_results_for_zeroday_plot` (from `adapted_evaluation_results_with_zeroday`)

2. **Complex logic to find correct results:**
   ```python
   if hasattr(self, 'base_evaluation_results_with_zeroday') and self.base_evaluation_results_with_zeroday:
       base_results_for_zeroday_plot = self.base_evaluation_results_with_zeroday
   elif evaluation_results and 'base_model' in evaluation_results:
       # Check if base_model has zero-day samples
       base_model_num_samples = ...
       if base_model_num_samples > 0:
           base_results_for_zeroday_plot = evaluation_results['base_model']
       else:
           # Re-evaluate with exclude_zero_day=False
   ```

3. **ALWAYS attempts to generate plot:**
   ```python
   # ALWAYS attempt to generate plot - the plot function handles missing/empty zero_day_only dicts
   # The visualization function will create default dicts with zero values if keys are missing
   base_zeroday = base_results_for_zeroday_plot.get('zero_day_only', {})
   adapted_zeroday = adapted_results_for_zeroday_plot.get('zero_day_only', {})
   # ... extensive logging ...
   zero_day_plot_path = self.visualizer.plot_zero_day_performance_comparison(
       base_results_for_zeroday_plot, adapted_results_for_zeroday_plot
   )
   ```

---

## 🐛 **The Problem**

### **Root Cause:**
After implementing the "fair comparison" fix (evaluating base and TTT models on the same test set excluding zero-day for Plot 2), the code was changed to:
1. Evaluate base model twice: once with `exclude_zero_day=True` (for Plot 2) and once with `exclude_zero_day=False` (for Plot 3)
2. Evaluate TTT model twice: once with `exclude_zero_day=True` (for Plot 2) and once with `exclude_zero_day=False` (for Plot 3)
3. Use separate variables (`base_results_for_zeroday_plot`, `adapted_results_for_zeroday_plot`) to access the correct results for Plot 3

### **Why Plot Might Not Generate:**

1. **Missing `base_evaluation_results_with_zeroday`:**
   - If `system.base_evaluation_results_with_zeroday` is not set, the code falls back to checking `evaluation_results['base_model']`
   - If `evaluation_results['base_model']` has `num_samples: 0` (from `exclude_zero_day=True`), it re-evaluates
   - But if re-evaluation fails or returns None, `base_results_for_zeroday_plot` might be None

2. **Missing `adapted_model_with_zeroday`:**
   - If `evaluation_results.get('adapted_model_with_zeroday', None)` is None, it falls back to `adapted_results`
   - But `adapted_results` might be from `exclude_zero_day=True` (no zero-day samples)

3. **Visualization Function Early Returns:**
   - The visualization function might have early returns that prevent plot generation
   - Even though the current version has fixes to remove early returns, the GitHub version has:
     ```python
     if not base_results or not ttt_results:
         return ""
     if not base_zero_day or not ttt_zero_day:
         return ""
     ```

---

## ✅ **Solution**

### **Option 1: Restore GitHub Version (Simplest)**
- Revert to GitHub's simple approach
- Use `base_results` and `adapted_results` directly
- But ensure they have `zero_day_only` keys with correct data

### **Option 2: Fix Current Version (Recommended)**
- Ensure `base_evaluation_results_with_zeroday` is always set in `main()`
- Ensure `adapted_evaluation_results_with_zeroday` is always set in `main()`
- Remove any conditional checks that prevent plot generation
- Ensure visualization function doesn't have early returns

### **Option 3: Hybrid Approach**
- Keep the fair comparison fix (evaluate twice)
- But simplify the plot generation logic to match GitHub version
- Use `evaluation_results['base_model_with_zeroday']` and `evaluation_results['adapted_model_with_zeroday']` directly

---

## 📊 **Current Status**

**Current Code:**
- ✅ Always attempts to generate plot (no conditional check blocking it)
- ✅ Visualization function has fixes to remove early returns
- ✅ Uses correct results (`base_evaluation_results_with_zeroday`, `adapted_evaluation_results_with_zeroday`)

**User's Changes (Attached):**
- Shows reverted to simpler version with conditional check
- `if 'zero_day_only' in base_results_for_zeroday_plot and 'zero_day_only' in adapted_results_for_zeroday_plot:`
- This conditional might prevent plot generation if keys are missing

---

## 🔧 **Recommended Fix**

1. **Ensure results are set correctly in `main()`:**
   ```python
   base_evaluation_results_with_zeroday = system.evaluate_base_model_only(exclude_zero_day=False)
   system.base_evaluation_results_with_zeroday = base_evaluation_results_with_zeroday
   
   adapted_evaluation_results_with_zeroday = system.evaluate_adapted_model(adapted_model, exclude_zero_day=False)
   system.adapted_evaluation_results_with_zeroday = adapted_evaluation_results_with_zeroday
   ```

2. **Simplify plot generation logic:**
   ```python
   # Use the results directly - they should always have zero_day_only keys
   base_results_for_zeroday_plot = getattr(system, 'base_evaluation_results_with_zeroday', None)
   adapted_results_for_zeroday_plot = getattr(system, 'adapted_evaluation_results_with_zeroday', None)
   
   if base_results_for_zeroday_plot and adapted_results_for_zeroday_plot:
       zero_day_plot_path = self.visualizer.plot_zero_day_performance_comparison(
           base_results_for_zeroday_plot, adapted_results_for_zeroday_plot
       )
   ```

3. **Ensure visualization function doesn't have early returns:**
   - Already fixed in current version
   - But verify it's not reverted
