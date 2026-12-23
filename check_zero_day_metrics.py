import json
import os
from pathlib import Path

# Find the latest performance metrics JSON file
performance_plots_dir = Path('performance_plots')
json_files = list(performance_plots_dir.glob('performance_metrics_*.json'))
if not json_files:
    print("Error: No performance metrics JSON files found in performance_plots/")
    exit(1)

# Get the latest file by modification time
latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
print(f"Using latest metrics file: {latest_file.name}\n")

with open(latest_file, 'r') as f:
    d = json.load(f)

base = d['evaluation_results']['base_model']
ttt = d['evaluation_results']['adapted_model']

print('=== ZERO-DAY DETECTION PERFORMANCE ===')
print('\nBase Model Zero-Day Only:')
zd_base = base.get('zero_day_only', {})
print(f'  Num Samples: {zd_base.get("num_samples", "N/A")}')
print(f'  Recall: {zd_base.get("recall", "N/A")}')
print(f'  Precision: {zd_base.get("precision", "N/A")}')
print(f'  F1: {zd_base.get("f1_score", "N/A")}')
print(f'  ZDR: {zd_base.get("zero_day_detection_rate", "N/A")}')

print('\nTTT Model Zero-Day Only:')
zd_ttt = ttt.get('zero_day_only', {})
print(f'  Num Samples: {zd_ttt.get("num_samples", "N/A")}')
print(f'  Recall: {zd_ttt.get("recall", "N/A")}')
print(f'  Precision: {zd_ttt.get("precision", "N/A")}')
print(f'  F1: {zd_ttt.get("f1_score", "N/A")}')
print(f'  ZDR: {zd_ttt.get("zero_day_detection_rate", "N/A")}')

if zd_base.get('recall') and zd_ttt.get('recall'):
    improvement = (zd_ttt.get('recall') - zd_base.get('recall')) * 100
    print(f'\nImprovement: {improvement:.2f}%')
