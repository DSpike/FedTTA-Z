# Mapping: Paper’s Bot-IoT Table vs Our Config

## Paper’s table (Type → Attacks)

| Type           | Attacks (subtypes)        | Training (example) |
|----------------|---------------------------|--------------------|
| **Analysis**   | Gathering OS Fingerprinting | 28,662          |
| **DDoS Attack**| DDoS TCP, DDoS UDP, DDoS HTTP | 1.5M+ each     |
| **BENIGN**     | BENIGN                    | 7,634              |
| **Information**| Keylogging (1,175); Service scanning (117,069) | — |
| **DoS Attack** | DoS TCP, DoS UDP, DoS HTTP | 985K, 1.6M, 2.4K |
| **Theft**      | Data theft                | 94                 |

---

## How this maps to our config

| Paper “Type”   | Paper subtypes              | Our `attack_types`   | Our label | In our loader? |
|----------------|-----------------------------|----------------------|-----------|----------------|
| **BENIGN**     | BENIGN                      | **Normal**           | 0         | Yes (known)    |
| **DDoS Attack**| DDoS TCP, UDP, HTTP         | **DDoS**             | 1         | Yes (known)    |
| **DoS Attack** | DoS TCP, UDP, HTTP          | **DoS**              | 2         | Yes (known)    |
| **Analysis**   | Gathering OS Fingerprinting | **Reconnaissance**   | 3         | Yes (zero-day) |
| **Information**| Keylogging, Service scanning| —                    | —         | **No**         |
| **Theft**      | Data theft                  | **Theft**            | None      | **Dropped**    |

So:

- **Analysis** in the paper = **Reconnaissance** in our config (OS fingerprinting / recon). We use it as zero-day.
- **Information** in the paper = Keylogging + Service scanning. We do **not** have this as a separate class; the loader only uses the **category** column (Normal, DDoS, DoS, Reconnaissance, Theft). If the raw CSV has “Information” as a category, or Keylogging/Service scan under another category, we’d need to add it.
- **Theft** in the paper = Data theft (94). We have `'Theft': None` in config, so it is **dropped** and not used.

---

## Summary

- **We match the paper for:** BENIGN (Normal), DDoS, DoS, and Analysis (Reconnaissance).
- **We do not include:**  
  - **Information** (Keylogging + Service scanning) as a class.  
  - **Theft** (Data theft) — it’s in config but set to `None` (dropped).

To align with the paper you would:

1. Add **Information** as a class (and ensure the loader loads rows whose category or subcategory is Keylogging / Service scanning, if present in your CSV).
2. Optionally add **Theft** as a class (e.g. give it a label and load it instead of dropping).

The raw Bot-IoT CSV may use **category** = "Reconnaissance" (not "Analysis") and may use **subcategory** for Keylogging, Service_scan, Data_theft; our loader currently uses only **category** and drops **subcategory**, so adding Information/Theft may require checking your actual CSV column values and extending the loader if needed.

---

## Why Information (Keylogging + Service scanning) is missing

1. **Not in `attack_types`**  
   In `config_proto.py`, the BoT-IoT mapping only has: `Normal`, `DDoS`, `DoS`, `Reconnaissance`, `Theft`. There is **no** `"Information"` key. So the loader never assigns a label to that category.

2. **Only the `category` column is used**  
   Labels come from `df['y'] = df['category'].str.strip().map(attack_types)`. If the CSV has `category == "Information"`, then `map(attack_types)` returns **NaN** (no key). Then all such rows are dropped by `df = df[df['y'].notna()]`. So every **Information** row is removed.

3. **`subcategory` is dropped**  
   The loader has `'subcategory'` in `_DROP_COLS`. So we never use Keylogging / Service scanning as such. If in the raw data those are only in **subcategory** (and `category` is e.g. "Reconnaissance" or "Information"), we either merge them into Reconnaissance or drop them (if category is unmapped). So we never get a separate **Information** class.

4. **File selection ignores Information**  
   We only load files whose scanned categories intersect `wanted_cats` (Normal, DDoS, DoS, Reconnaissance). So files that contain **only** `category == "Information"` are never loaded; and in files that mix Reconnaissance and Information, Information rows are still dropped at the mapping step.

**Summary:** Information is missing because we never added it to `attack_types`, we label only from `category`, we drop `subcategory`, and we drop any row whose category does not map to a label. To add Information (Keylogging + Service scanning) you need to: add `"Information"` to `attack_types` with a label, include it in `wanted_cats` and in the file-selection logic so that files containing Information are loaded, and (if needed) use subcategory to map Keylogging/Service scan to Information.
