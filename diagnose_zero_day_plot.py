#!/usr/bin/env python3
"""
Diagnostic script to check why zero-day performance comparison plot is not being generated
"""

import json
import os
from pathlib import Path

# Find the latest performance metrics JSON file
performance_plots_dir = Path('performance_plots')
json_files = list(performance_plots_dir.glob('performance_metrics_*.json'))

if not json_files:
    print("❌ Error: No performance metrics JSON files found in performance_plots/")
    exit(1)

# Get the latest file by modification time
latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
print(f"📊 Using latest metrics file: {latest_file.name}\n")

with open(latest_file, 'r') as f:
    data = json.load(f)

evaluation_results = data.get('evaluation_results', {})

print("="*80)
print("DIAGNOSTIC: Zero-Day Performance Comparison Plot")
print("="*80)

# Check base_model
print("\n1. BASE MODEL (base_model):")
base_model = evaluation_results.get('base_model', None)
if base_model:
    print(f"   ✅ base_model exists")
    base_zeroday = base_model.get('zero_day_only', {})
    if base_zeroday:
        print(f"   ✅ zero_day_only exists")
        print(f"      num_samples: {base_zeroday.get('num_samples', 'N/A')}")
        print(f"      accuracy: {base_zeroday.get('accuracy', 'N/A')}")
        print(f"      recall: {base_zeroday.get('recall', 'N/A')}")
        print(f"      Keys: {list(base_zeroday.keys())}")
    else:
        print(f"   ❌ zero_day_only does NOT exist in base_model")
        print(f"      Available keys: {list(base_model.keys())}")
else:
    print(f"   ❌ base_model does NOT exist in evaluation_results")

# Check adapted_model_with_zeroday
print("\n2. TTT MODEL (adapted_model_with_zeroday):")
adapted_with_zeroday = evaluation_results.get('adapted_model_with_zeroday', None)
if adapted_with_zeroday:
    print(f"   ✅ adapted_model_with_zeroday exists")
    adapted_zeroday = adapted_with_zeroday.get('zero_day_only', {})
    if adapted_zeroday:
        print(f"   ✅ zero_day_only exists")
        print(f"      num_samples: {adapted_zeroday.get('num_samples', 'N/A')}")
        print(f"      accuracy: {adapted_zeroday.get('accuracy', 'N/A')}")
        print(f"      recall: {adapted_zeroday.get('recall', 'N/A')}")
        print(f"      Keys: {list(adapted_zeroday.keys())}")
    else:
        print(f"   ❌ zero_day_only does NOT exist in adapted_model_with_zeroday")
        print(f"      Available keys: {list(adapted_with_zeroday.keys())}")
else:
    print(f"   ❌ adapted_model_with_zeroday does NOT exist in evaluation_results")
    print(f"   Checking adapted_model as fallback...")
    adapted_model = evaluation_results.get('adapted_model', None)
    if adapted_model:
        print(f"   ⚠️  adapted_model exists (but this is WITHOUT zero-day)")
        adapted_zeroday = adapted_model.get('zero_day_only', {})
        if adapted_zeroday:
            print(f"      zero_day_only exists with num_samples: {adapted_zeroday.get('num_samples', 'N/A')}")
        else:
            print(f"      zero_day_only does NOT exist")

# Summary
print("\n" + "="*80)
print("SUMMARY:")
print("="*80)

base_has_zeroday = base_model and 'zero_day_only' in base_model if base_model else False
adapted_has_zeroday = adapted_with_zeroday and 'zero_day_only' in adapted_with_zeroday if adapted_with_zeroday else False

if base_has_zeroday and adapted_has_zeroday:
    base_num = base_model['zero_day_only'].get('num_samples', 0)
    adapted_num = adapted_with_zeroday['zero_day_only'].get('num_samples', 0)
    
    if base_num > 0 and adapted_num > 0:
        print("✅ Both models have zero_day_only with samples > 0")
        print(f"   Base: {base_num} samples, Adapted: {adapted_num} samples")
        print("   ✅ Plot SHOULD be generated!")
    else:
        print("❌ PROBLEM: zero_day_only exists but num_samples is 0")
        print(f"   Base: {base_num} samples, Adapted: {adapted_num} samples")
        print("   ❌ This means NO zero-day samples were found during evaluation!")
        print("\n   ROOT CAUSE: Zero-day samples are not being extracted correctly.")
        print("   Possible reasons:")
        print("   1. Zero-day mask is not being created correctly")
        print("   2. Zero-day attack label doesn't match test data")
        print("   3. Zero-day samples were filtered out during preprocessing")
else:
    print("❌ PROBLEM: zero_day_only does NOT exist in one or both models")
    print(f"   base_model has zero_day_only: {base_has_zeroday}")
    print(f"   adapted_model_with_zeroday has zero_day_only: {adapted_has_zeroday}")
    print("\n   ROOT CAUSE: Evaluation results don't contain zero-day metrics.")
    print("   This means the evaluation functions didn't create zero_day_only dictionaries.")

print("\n" + "="*80)
print("All evaluation_results keys:")
print("="*80)
print(f"   {list(evaluation_results.keys())}")
