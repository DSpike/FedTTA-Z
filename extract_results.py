#!/usr/bin/env python
"""Extract key metrics from the latest log file"""
import re

log_file = "run_output.log"

with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
    content = f.read()

print("=" * 80)
print("LATEST RUN RESULTS ANALYSIS")
print("=" * 80)

# Extract embedding quality
embedding_pattern = r"Attack samples.*?(\d+)\s+closer to Normal proto.*?(\d+)\s+closer to Attack proto"
embedding_matches = re.findall(embedding_pattern, content)
if embedding_matches:
    print("\n📊 EMBEDDING QUALITY (Latest):")
    for match in embedding_matches[-3:]:  # Last 3 occurrences
        normal_closer, attack_closer = match
        total = int(normal_closer) + int(attack_closer)
        if total > 0:
            pct = (int(attack_closer) / total) * 100
            print(f"   Attack samples closer to Attack proto: {pct:.2f}% ({attack_closer}/{total})")

# Extract base model metrics
print("\n📈 BASE MODEL PERFORMANCE:")
base_patterns = {
    'ROC AUC': r"ROC AUC[:\s]+([\d.]+)",
    'AUC-PR': r"AUC-PR[:\s]+([\d.]+)",
    'F1-Score': r"F1-Score[:\s]+([\d.]+)",
    'Recall': r"Recall[:\s]+([\d.]+)",
    'Precision': r"Precision[:\s]+([\d.]+)",
    'Accuracy': r"Accuracy[:\s]+([\d.]+)"
}

for metric, pattern in base_patterns.items():
    matches = re.findall(pattern, content)
    if matches:
        print(f"   {metric}: {matches[-1]}")

# Extract TTT metrics
print("\n📈 TTT MODEL PERFORMANCE:")
ttt_patterns = {
    'ROC AUC': r"TTT.*?ROC AUC[:\s]+([\d.]+)",
    'AUC-PR': r"TTT.*?AUC-PR[:\s]+([\d.]+)",
    'F1-Score': r"TTT.*?F1-Score[:\s]+([\d.]+)",
}

for metric, pattern in ttt_patterns.items():
    matches = re.findall(pattern, content)
    if matches:
        print(f"   {metric}: {matches[-1]}")

# Extract zero-day metrics
print("\n🎯 ZERO-DAY DETECTION:")
zdr_pattern = r"Zero-Day Detection Rate[:\s]+([\d.]+)"
zdr_matches = re.findall(zdr_pattern, content)
if zdr_matches:
    print(f"   Zero-Day Detection Rate: {zdr_matches[-1]}%")

print("\n" + "=" * 80)
