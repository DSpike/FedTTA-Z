"""
Quick script to check if diagnostic output was captured or to test the diagnostic
"""
import json
import os
from pathlib import Path

# Check system state file for any diagnostic info
state_file = "enhanced_blockchain_federated_system_state.json"
if os.path.exists(state_file):
    print(f"Checking {state_file} for diagnostic information...")
    with open(state_file, 'r') as f:
        state = json.load(f)
    
    # Look for evaluation results
    if 'evaluation_results' in state:
        eval_results = state['evaluation_results']
        if 'base_model' in eval_results:
            base = eval_results['base_model']
            print("\n=== BASE MODEL RESULTS ===")
            print(f"ROC AUC: {base.get('roc_auc', 'N/A')}")
            print(f"AUC-PR: {base.get('auc_pr', 'N/A')}")
            print(f"Recall: {base.get('recall', 'N/A')}")
            print(f"Precision: {base.get('precision', 'N/A')}")
            print(f"F1-Score: {base.get('f1_score', 'N/A')}")
            
            # Check if there's any diagnostic info
            if 'diagnostic' in base:
                print("\n=== DIAGNOSTIC INFO ===")
                print(json.dumps(base['diagnostic'], indent=2))
            else:
                print("\n⚠️ No diagnostic info found in state file")
                print("Diagnostic output may have gone to console/logs")

# Check for recent log files
print("\n=== Checking for recent log files ===")
log_files = list(Path('.').glob('*.log'))
if log_files:
    recent_logs = sorted(log_files, key=lambda x: x.stat().st_mtime, reverse=True)[:3]
    for log_file in recent_logs:
        print(f"\n{log_file.name} - Modified: {os.path.getmtime(log_file)}")
        # Try to find diagnostic output
        try:
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                if 'DISTANCE-BASED CLASSIFICATION DIAGNOSTIC' in content:
                    print(f"  ✅ Found diagnostic output in {log_file.name}")
                    # Extract diagnostic section
                    lines = content.split('\n')
                    in_diagnostic = False
                    diagnostic_lines = []
                    for line in lines:
                        if 'DISTANCE-BASED CLASSIFICATION DIAGNOSTIC' in line:
                            in_diagnostic = True
                            diagnostic_lines.append(line)
                        elif in_diagnostic:
                            if line.strip() and not line.startswith(' ') and 'DISTANCE-BASED' not in line:
                                # End of diagnostic section
                                break
                            diagnostic_lines.append(line)
                    
                    if diagnostic_lines:
                        print("\n  Diagnostic Output:")
                        for line in diagnostic_lines[:20]:  # First 20 lines
                            print(f"    {line}")
                else:
                    print(f"  ⚠️ No diagnostic output found in {log_file.name}")
        except Exception as e:
            print(f"  ❌ Error reading {log_file.name}: {e}")

print("\n=== RECOMMENDATION ===")
print("If diagnostic output is not found, run main.py again with output redirection:")
print("  python main.py 2>&1 | tee run_with_diagnostic.log")
print("This will capture all output including the diagnostic information.")

