#!/usr/bin/env python
"""Simple script to verify k_shot is 50 - clears cache automatically"""
import sys

# Clear ALL config-related modules from cache
modules_to_remove = [k for k in list(sys.modules.keys()) if 'config' in k]
for mod in modules_to_remove:
    del sys.modules[mod]

# Import fresh
from config import config

print("=" * 70)
print("k_shot VERIFICATION (Actual Project)")
print("=" * 70)
print(f"k_shot value: {config.k_shot}")
print(f"num_clients: {config.num_clients}")
print(f"num_rounds: {config.num_rounds}")
print(f"Expected k_shot: 50")
print(f"Status: {'✅ CORRECT' if config.k_shot == 50 else '❌ WRONG - Override not working!'}")
print("=" * 70)

if config.k_shot == 50:
    print("\n✅ SUCCESS: k_shot is correctly set to 50!")
    print("   The override is working. When you run 'python main.py',")
    print("   it will use k_shot=50 (10 samples per attack type).")
else:
    print(f"\n❌ ERROR: k_shot is {config.k_shot}, not 50!")
    print("   The override is NOT working. Check config.py line 343.")
