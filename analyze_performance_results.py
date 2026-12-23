"""
Analyze Base Model and TTT Model Performance
"""

import json
import glob
import os

def analyze_latest_performance():
    """Analyze the most recent performance metrics"""
    
    # Find most recent performance metrics file
    metrics_files = glob.glob('performance_plots/performance_metrics_*.json')
    if not metrics_files:
        print("❌ No performance metrics files found!")
        return
    
    # Get most recent file
    latest_file = max(metrics_files, key=os.path.getmtime)
    print(f"📊 Analyzing: {os.path.basename(latest_file)}\n")
    
    with open(latest_file, 'r') as f:
        data = json.load(f)
    
    eval_results = data.get('evaluation_results', {})
    
    # Base Model Results
    base_model = eval_results.get('base_model', {})
    base_zeroday = base_model.get('zero_day_only', {})
    base_nonzeroday = base_model.get('non_zero_day', {})
    
    # TTT Model Results
    ttt_model = eval_results.get('adapted_model', {})
    ttt_zeroday = ttt_model.get('zero_day_only', {})
    ttt_nonzeroday = ttt_model.get('non_zero_day', {})
    
    print("=" * 80)
    print("PERFORMANCE INVESTIGATION: BASE MODEL vs TTT MODEL")
    print("=" * 80)
    
    # Base Model Performance
    print("\n📊 BASE MODEL PERFORMANCE")
    print("-" * 80)
    print(f"Overall Metrics:")
    print(f"  Accuracy:     {base_model.get('accuracy', 0):.4f} ({base_model.get('accuracy', 0)*100:.2f}%)")
    print(f"  F1-Score:     {base_model.get('f1_score', 0):.4f}")
    print(f"  Precision:    {base_model.get('precision', 0):.4f}")
    print(f"  Recall:       {base_model.get('recall', 0):.4f}")
    print(f"  ROC-AUC:      {base_model.get('roc_auc', 0):.4f}")
    print(f"  AUC-PR:       {base_model.get('auc_pr', 0):.4f}")
    print(f"  MCC:          {base_model.get('mcc', 0):.4f}")
    
    print(f"\nZero-Day Specific Metrics:")
    print(f"  Zero-day samples: {base_zeroday.get('num_samples', 0)}")
    if base_zeroday.get('num_samples', 0) > 0:
        print(f"  Accuracy:        {base_zeroday.get('accuracy', 0):.4f} ({base_zeroday.get('accuracy', 0)*100:.2f}%)")
        print(f"  Precision:      {base_zeroday.get('precision', 0):.4f}")
        print(f"  Recall:         {base_zeroday.get('recall', 0):.4f}")
        print(f"  F1-Score:       {base_zeroday.get('f1_score', 0):.4f}")
        print(f"  Detection Rate: {base_zeroday.get('zero_day_detection_rate', 0):.4f}")
        print(f"  AUC-PR:         {base_zeroday.get('auc_pr', 'N/A')}")
    else:
        print(f"  ⚠️  No zero-day samples evaluated (excluded from base model evaluation)")
    
    print(f"\nNon-Zero-Day Metrics:")
    print(f"  Samples:      {base_nonzeroday.get('num_samples', 0)}")
    if base_nonzeroday.get('num_samples', 0) > 0:
        print(f"  Accuracy:     {base_nonzeroday.get('accuracy', 0):.4f} ({base_nonzeroday.get('accuracy', 0)*100:.2f}%)")
        print(f"  Precision:   {base_nonzeroday.get('precision', 0):.4f}")
        print(f"  Recall:      {base_nonzeroday.get('recall', 0):.4f}")
        print(f"  F1-Score:    {base_nonzeroday.get('f1_score', 0):.4f}")
    
    # TTT Model Performance
    print("\n" + "=" * 80)
    print("📈 TTT MODEL PERFORMANCE")
    print("-" * 80)
    print(f"Overall Metrics:")
    print(f"  Accuracy:     {ttt_model.get('accuracy', 0):.4f} ({ttt_model.get('accuracy', 0)*100:.2f}%)")
    print(f"  F1-Score:     {ttt_model.get('f1_score', 0):.4f}")
    print(f"  Precision:    {ttt_model.get('precision', 0):.4f}")
    print(f"  Recall:       {ttt_model.get('recall', 0):.4f}")
    print(f"  ROC-AUC:      {ttt_model.get('roc_auc', 0):.4f}")
    print(f"  AUC-PR:       {ttt_model.get('auc_pr', 0):.4f}")
    print(f"  MCC:          {ttt_model.get('mcc', 0):.4f}")
    print(f"  FAR:          {ttt_model.get('far', 0):.4f}")
    
    print(f"\nZero-Day Specific Metrics:")
    print(f"  Zero-day samples: {ttt_zeroday.get('num_samples', 0)}")
    if ttt_zeroday.get('num_samples', 0) > 0:
        print(f"  Accuracy:        {ttt_zeroday.get('accuracy', 0):.4f} ({ttt_zeroday.get('accuracy', 0)*100:.2f}%)")
        print(f"  Precision:      {ttt_zeroday.get('precision', 0):.4f}")
        print(f"  Recall:         {ttt_zeroday.get('recall', 0):.4f}")
        print(f"  F1-Score:       {ttt_zeroday.get('f1_score', 0):.4f}")
        print(f"  Detection Rate: {ttt_zeroday.get('zero_day_detection_rate', 0):.4f}")
        print(f"  AUC-PR:         {ttt_zeroday.get('auc_pr', 'N/A')}")
    else:
        print(f"  ⚠️  No zero-day samples found!")
    
    print(f"\nNon-Zero-Day Metrics:")
    print(f"  Samples:      {ttt_nonzeroday.get('num_samples', 0)}")
    if ttt_nonzeroday.get('num_samples', 0) > 0:
        print(f"  Accuracy:     {ttt_nonzeroday.get('accuracy', 0):.4f} ({ttt_nonzeroday.get('accuracy', 0)*100:.2f}%)")
        print(f"  Precision:   {ttt_nonzeroday.get('precision', 0):.4f}")
        print(f"  Recall:      {ttt_nonzeroday.get('recall', 0):.4f}")
        print(f"  F1-Score:    {ttt_nonzeroday.get('f1_score', 0):.4f}")
    
    # Comparison
    print("\n" + "=" * 80)
    print("📊 PERFORMANCE COMPARISON")
    print("-" * 80)
    
    base_acc = base_model.get('accuracy', 0)
    ttt_acc = ttt_model.get('accuracy', 0)
    acc_improvement = ttt_acc - base_acc
    
    base_f1 = base_model.get('f1_score', 0)
    ttt_f1 = ttt_model.get('f1_score', 0)
    f1_improvement = ttt_f1 - base_f1
    
    base_auc = base_model.get('auc_pr', 0)
    ttt_auc = ttt_model.get('auc_pr', 0)
    auc_improvement = ttt_auc - base_auc
    
    print(f"Overall Performance:")
    print(f"  Accuracy:  {base_acc:.4f} → {ttt_acc:.4f} ({acc_improvement:+.4f}, {acc_improvement*100:+.2f}%)")
    print(f"  F1-Score:  {base_f1:.4f} → {ttt_f1:.4f} ({f1_improvement:+.4f}, {f1_improvement*100:+.2f}%)")
    print(f"  AUC-PR:    {base_auc:.4f} → {ttt_auc:.4f} ({auc_improvement:+.4f}, {auc_improvement*100:+.2f}%)")
    
    if base_zeroday.get('num_samples', 0) > 0 and ttt_zeroday.get('num_samples', 0) > 0:
        base_zd_acc = base_zeroday.get('accuracy', 0)
        ttt_zd_acc = ttt_zeroday.get('accuracy', 0)
        zd_acc_improvement = ttt_zd_acc - base_zd_acc
        
        base_zd_f1 = base_zeroday.get('f1_score', 0)
        ttt_zd_f1 = ttt_zeroday.get('f1_score', 0)
        zd_f1_improvement = ttt_zd_f1 - base_zd_f1
        
        print(f"\nZero-Day Performance:")
        print(f"  Accuracy:  {base_zd_acc:.4f} → {ttt_zd_acc:.4f} ({zd_acc_improvement:+.4f}, {zd_acc_improvement*100:+.2f}%)")
        print(f"  F1-Score:  {base_zd_f1:.4f} → {ttt_zd_f1:.4f} ({zd_f1_improvement:+.4f}, {zd_f1_improvement*100:+.2f}%)")
        print(f"  Detection Rate: {base_zeroday.get('zero_day_detection_rate', 0):.4f} → {ttt_zeroday.get('zero_day_detection_rate', 0):.4f}")
    else:
        print(f"\n⚠️  Zero-Day Comparison: Base model has {base_zeroday.get('num_samples', 0)} samples, TTT has {ttt_zeroday.get('num_samples', 0)} samples")
        print(f"   (Base model was evaluated with exclude_zero_day=True)")
    
    # Analysis
    print("\n" + "=" * 80)
    print("🔍 ANALYSIS")
    print("-" * 80)
    
    if base_acc < 0.6:
        print(f"⚠️  Base model accuracy is LOW ({base_acc:.2%})")
        print(f"   - May need more training rounds (currently 3, should be 10+)")
        print(f"   - May need better model architecture or hyperparameters")
    elif base_acc < 0.75:
        print(f"⚠️  Base model accuracy is MODERATE ({base_acc:.2%})")
        print(f"   - Could improve with more training rounds")
    else:
        print(f"✅ Base model accuracy is GOOD ({base_acc:.2%})")
    
    if ttt_acc > base_acc:
        improvement_pct = (ttt_acc - base_acc) / base_acc * 100
        print(f"\n✅ TTT improves base model by {improvement_pct:.2f}%")
        if improvement_pct > 10:
            print(f"   - STRONG improvement! TTT is highly effective")
        elif improvement_pct > 5:
            print(f"   - MODERATE improvement - TTT is working")
        else:
            print(f"   - SMALL improvement - TTT has marginal benefit")
    else:
        print(f"\n❌ TTT does NOT improve base model")
        print(f"   - TTT accuracy ({ttt_acc:.2%}) < Base accuracy ({base_acc:.2%})")
        print(f"   - Possible issues: TTT overfitting, poor adaptation, or base model too good")
    
    if base_zeroday.get('num_samples', 0) == 0:
        print(f"\n⚠️  Base model zero-day metrics are missing!")
        print(f"   - Base model was evaluated with exclude_zero_day=True")
        print(f"   - Need to evaluate base model WITH zero-day for comparison")
    
    if ttt_zeroday.get('num_samples', 0) > 0:
        ttt_zd_detection = ttt_zeroday.get('zero_day_detection_rate', 0)
        if ttt_zd_detection > 0.9:
            print(f"\n✅ TTT zero-day detection is EXCELLENT ({ttt_zd_detection:.2%})")
        elif ttt_zd_detection > 0.75:
            print(f"\n✅ TTT zero-day detection is GOOD ({ttt_zd_detection:.2%})")
        else:
            print(f"\n⚠️  TTT zero-day detection is MODERATE ({ttt_zd_detection:.2%})")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    analyze_latest_performance()

