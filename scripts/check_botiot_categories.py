"""Quick script to list category and subcategory values in BoT-IoT CSVs."""
import pandas as pd
import glob
import os

files = sorted(
    [f for f in glob.glob("BoT-IoT/data_*.csv") if "names" not in f],
    key=lambda x: int(x.replace("BoT-IoT/data_", "").replace(".csv", ""))
    if x.replace("BoT-IoT/data_", "").replace(".csv", "").isdigit()
    else 0,
)
all_cats = set()
all_subcats = set()
for f in files:
    df = pd.read_csv(f, nrows=5000)
    if "category" in df.columns:
        all_cats.update(df["category"].dropna().astype(str).str.strip().unique())
    subcol = [c for c in df.columns if "subcategory" in c.lower()]
    for c in subcol:
        all_subcats.update(df[c].dropna().astype(str).str.strip().unique())

print("=== Your BoT-IoT CSV files ===")
print("Unique category values:", sorted(all_cats))
print("Unique subcategory values:", sorted(all_subcats))
print()
print("Conclusion:")
if "Information" not in all_cats and "Theft" not in all_cats:
    print("- No 'Information' or 'Theft' category in these CSVs.")
    print("- Keylogging and Data theft are NOT present in this dataset extract.")
if "Reconnaissance" in all_cats and "Service_Scan" in all_subcats:
    print("- Service scanning IS present: category=Reconnaissance, subcategory=Service_Scan")
    print("- In our pipeline these are labelled as Reconnaissance (zero-day).")
