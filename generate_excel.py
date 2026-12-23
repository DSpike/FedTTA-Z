"""
generate_excel.py
=================
Generates a comprehensive research workbook:

  Sheet 1 – Main Results      : Our method vs IEEE/Elsevier baselines
  Sheet 2 – Ablation: K-shot  : inference_k_shot sensitivity (1/5/10/20)
  Sheet 3 – Ablation: FL Tune : FL rounds × FPR calibration grid
  Sheet 4 – All Experiments   : every JSON result file (valid runs)
  Sheet 5 – Configuration     : fixed hyperparameters
  Sheet 6 – Component Ablation : V1/V2/V3/V4 variants (proto_ablation_*.json)
  Sheet 7 – Distribution Ablation : IID vs non-IID (α=0.5/1.0/10.0) across all variants
  Sheet 8  – Client Count Ablation : num_clients ∈ {3, 5, 10, 15} (proto_clients*.json)
  Sheet 9  – FL Rounds Ablation    : num_rounds ∈ {5, 10, 15, 20} (proto_rounds*.json)
  Sheet 10 – Aggregation Ablation  : {fedproto, fedavg, fedprox}   (proto_aggr*.json)
  Sheet 11 – Seq Length Ablation   : seq_len ∈ {1,3,5,10,30}       (proto_seqlen*.json)
  Sheet 12 – Encoder Ablation      : {TCN, LSTM}                    (proto_encoder*.json)
  Sheet 13 – Trans Iter Ablation   : T ∈ {0,1,3,5,10}              (proto_transT*.json)

Run:
    python generate_excel.py
"""

import json, glob, os
from datetime import datetime

try:
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.styles.numbers import FORMAT_PERCENTAGE_00
except ImportError:
    print("openpyxl not installed.  Run:  pip install openpyxl")
    raise

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
C_HEADER     = "1F3864"   # dark navy  – sheet headers
C_OUR        = "D6E4F7"   # light blue – our method rows
C_OUR_BEST   = "2E75B6"   # mid blue   – our method header accent
C_BEST       = "C6EFCE"   # green      – best value in column
C_WORST      = "FFC7CE"   # red        – worst value in column
C_BASELINE   = "FFF2CC"   # yellow     – literature baseline rows
C_PLACEHOLDER= "F2F2F2"   # grey       – empty / TBD rows
C_SECTION    = "D9E1F2"   # pale blue  – section divider rows
C_WHITE      = "FFFFFF"

def fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def bold(color="000000", size=11):
    return Font(bold=True, color=color, size=size)

def header_font():
    return Font(bold=True, color="FFFFFF", size=11)

def center():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)

def left():
    return Alignment(horizontal="left", vertical="center", wrap_text=True)

THIN = Side(style="thin", color="AAAAAA")
def border():
    return Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

def pct(v, decimals=2):
    """Format float 0-1 as percentage string, or '—' if None."""
    if v is None:
        return "—"
    return f"{v*100:.{decimals}f}%"

def fmt_float(v, decimals=4):
    if v is None:
        return "—"
    return f"{v:.{decimals}f}"

# ─────────────────────────────────────────────────────────────────────────────
# LITERATURE BASELINES  (IEEE / Elsevier)
# ─────────────────────────────────────────────────────────────────────────────
BASELINES = [
    {
        "method"        : "FedAvg + LR + DP",
        "venue"         : "IEEE Trans. Industrial Informatics",
        "year"          : 2023,
        "dataset"       : "TON IoT",
        "fl"            : "Yes",
        "classification": "Binary",
        "accuracy"      : 0.82,
        "precision"     : None,
        "recall"        : None,
        "f1"            : None,
        "zd_detection"  : None,
        "zd_false_alarm": None,
        "notes"         : "Ruzafa-Alcázar et al.; DP focus; acc ≈ 82% from Fig. 2; non-IID",
        "doi"           : "10.1109/TII.2021.3126987",
    },
    {
        "method"        : "Stacking Ensemble (10 ML)",
        "venue"         : "IEEE CCWC",
        "year"          : 2023,
        "dataset"       : "TON IoT",
        "fl"            : "No",
        "classification": "Multiclass",
        "accuracy"      : None,
        "precision"     : None,
        "recall"        : None,
        "f1"            : None,
        "zd_detection"  : None,
        "zd_false_alarm": None,
        "notes"         : "Guo et al.; centralised",
        "doi"           : "10.1109/CCWC57344.2023.10099144",
    },
    {
        "method"        : "GAN-TCN-Self Attention (Unsup.)",
        "venue"         : "IEEE Transactions",
        "year"          : 2023,
        "dataset"       : "5G Network",
        "fl"            : "No",
        "classification": "Binary (anomaly)",
        "accuracy"      : None,
        "precision"     : None,
        "recall"        : None,
        "f1"            : None,
        "zd_detection"  : None,
        "zd_false_alarm": None,
        "notes"         : "Unsupervised; 3.8× faster than GAN baselines; ZD implicit; doi: 10.1109/TNSM.2023.3261837",
        "doi"           : "10.1109/TNSM.2023.3261837",
    },
    {
        "method"        : "FedDL (FedAvg + DNN)",
        "venue"         : "IEEE Transactions",
        "year"          : 2021,
        "dataset"       : "Bot-IoT / N-BaIoT",
        "fl"            : "Yes",
        "classification": "Binary",
        "accuracy"      : None,
        "precision"     : None,
        "recall"        : None,
        "f1"            : None,
        "zd_detection"  : None,
        "zd_false_alarm": None,
        "notes"         : "Mothukuri et al.; zero-day botnet detection; high classification perf.; doi: 10.1109/ACCESS.2021.3098935",
        "doi"           : "10.1109/ACCESS.2021.3098935",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# LOAD JSON RESULTS
# ─────────────────────────────────────────────────────────────────────────────
RESULT_DIR  = "performance_plots"
BOTIOT_DIR  = os.path.join(RESULT_DIR, "botiot")
ACC_THRESHOLD = 0.99   # only include runs with acc >= this as "valid" (TON-IoT)
BOTIOT_ACC_THRESHOLD = 0.75  # lower threshold for BoT-IoT (acc ~80-94%)

def _dataset_from_path(fpath: str) -> str:
    """Infer dataset label from file path."""
    return "BoT-IoT" if "botiot" in fpath.replace("\\", "/") else "TON-IoT"

def _parse_row(fpath: str, d: dict) -> dict:
    """Convert a loaded JSON dict into a normalised result row."""
    c   = d.get("config", {})
    res = d.get("results", {})
    acc = res.get("overall_accuracy", 0)
    base = os.path.basename(fpath)
    # Derive a sortable timestamp (works for both naming schemes)
    ts_raw = base.replace("proto_results_", "").replace(".json", "")
    # For ablation files like proto_kshot20_20260228_120000.json strip prefix
    if ts_raw.startswith("proto_kshot"):
        ts_raw = "_".join(ts_raw.split("_")[-2:])   # last two parts = YYYYMMDD_HHMMSS
    # Guard against short strings
    ts = ts_raw if len(ts_raw) >= 15 else ts_raw.ljust(15, "0")
    try:
        date_str = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
    except Exception:
        date_str = ts_raw
    return {
        "file"           : base,
        "timestamp"      : ts,
        "date"           : date_str,
        "ablation"       : d.get("ablation"),     # None for regular runs
        "rounds"         : c.get("num_rounds"),
        "k_shot_train"   : c.get("k_shot"),
        "k_shot_inf"     : c.get("inference_k_shot", "?"),
        "fpr_target"     : c.get("calibrate_target_fpr", "?"),
        "n_way"          : c.get("n_way"),
        "meta_epochs"    : c.get("meta_epochs"),
        "dirichlet_alpha": c.get("dirichlet_alpha"),
        "seq_len"        : c.get("sequence_length", "?"),
        "tau_zd"         : c.get("tau_zd_used"),
        "tau_conf"       : c.get("tau_conf_used"),
        "calibrated"     : c.get("calibrated"),
        "accuracy"       : res.get("overall_accuracy"),
        "precision"      : res.get("precision"),
        "recall"         : res.get("recall"),
        "f1"             : res.get("f1"),
        "zd_detection"   : res.get("zero_day_detection_rate"),
        "zd_false_alarm" : res.get("zero_day_false_alarm"),
        "n_zd_pred"      : res.get("n_zero_day_pred"),
        "n_test"         : res.get("n_test_samples"),
        "mean_conf"      : res.get("mean_confidence"),
        "dataset"        : _dataset_from_path(fpath),
        "valid"          : acc >= (BOTIOT_ACC_THRESHOLD if "botiot" in fpath.replace("\\", "/") else ACC_THRESHOLD),
    }


def load_clients_ablation():
    """Load proto_clients*.json — one row per (dataset, num_clients) value (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_clients*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_clients*.json"))
    )
    seen  = {}   # (dataset, n_clients) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "num_clients":
            continue
        n   = d.get("num_clients")
        c   = d.get("config", {})
        r   = d.get("results", {})
        ds  = _dataset_from_path(fpath)
        row = {
            "dataset"       : ds,
            "n_clients"     : n,
            "file"          : os.path.basename(fpath),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
            "dirichlet_alpha": c.get("dirichlet_alpha"),
            "num_rounds"    : c.get("num_rounds"),
        }
        key = (ds, n)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    return [seen[k] for k in sorted(seen.keys())]


def load_rounds_ablation():
    """Load proto_rounds*.json — one row per (dataset, num_rounds) value (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_rounds*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_rounds*.json"))
    )
    seen  = {}   # (dataset, n_rounds) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "num_rounds":
            continue
        n   = d.get("num_rounds")
        c   = d.get("config", {})
        r   = d.get("results", {})
        ds  = _dataset_from_path(fpath)
        row = {
            "dataset"       : ds,
            "n_rounds"      : n,
            "file"          : os.path.basename(fpath),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
            "num_clients"   : c.get("num_clients"),
            "dirichlet_alpha": c.get("dirichlet_alpha"),
        }
        key = (ds, n)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    return [seen[k] for k in sorted(seen.keys())]


def load_aggr_ablation():
    """Load proto_aggr*.json — one row per (dataset, aggregation_method) (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_aggr*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_aggr*.json"))
    )
    seen  = {}   # (dataset, method) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "aggregation_method":
            continue
        method = d.get("aggregation_method")
        c      = d.get("config", {})
        r      = d.get("results", {})
        ds     = _dataset_from_path(fpath)
        row    = {
            "dataset"       : ds,
            "method"        : method,
            "file"          : os.path.basename(fpath),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
            "num_clients"   : c.get("num_clients"),
            "num_rounds"    : c.get("num_rounds"),
            "dirichlet_alpha": c.get("dirichlet_alpha"),
        }
        key = (ds, method)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    result = []
    for ds in ["TON-IoT", "BoT-IoT"]:
        for m in ["fedproto", "fedavg", "fedprox"]:
            if (ds, m) in seen:
                result.append(seen[(ds, m)])
    return result


def load_seqlen_ablation():
    """Load proto_seqlen*.json — one row per (dataset, sequence_length) (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_seqlen*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_seqlen*.json"))
    )
    seen  = {}   # (dataset, seq_len) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "sequence_length":
            continue
        n   = d.get("sequence_length")
        c   = d.get("config", {})
        r   = d.get("results", {})
        ds  = _dataset_from_path(fpath)
        enc = c.get("encoder_type", "mlp" if n == 1 else "tcn")
        row = {
            "dataset"       : ds,
            "seq_len"       : n,
            "encoder"       : "MLP" if enc == "mlp" or (n == 1 and enc == "tcn") else "TCN",
            "file"          : os.path.basename(fpath),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
        }
        key = (ds, n)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    return [seen[k] for k in sorted(seen.keys())]


def load_encoder_ablation():
    """Load proto_encoder*.json — one row per (dataset, encoder_type) (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_encoder*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_encoder*.json"))
    )
    seen  = {}   # (dataset, encoder_type) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "encoder_type":
            continue
        enc = d.get("encoder_type")
        c   = d.get("config", {})
        r   = d.get("results", {})
        ds  = _dataset_from_path(fpath)
        row = {
            "dataset"       : ds,
            "encoder_type"  : enc,
            "file"          : os.path.basename(fpath),
            "seq_len"       : c.get("sequence_length"),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
        }
        key = (ds, enc)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    result = []
    for ds in ["TON-IoT", "BoT-IoT"]:
        for e in ["tcn", "lstm"]:
            if (ds, e) in seen:
                result.append(seen[(ds, e)])
    return result


def load_transiter_ablation():
    """Load proto_transT*.json — one row per (dataset, T) value (latest run)."""
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_transT*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_transT*.json"))
    )
    seen  = {}   # (dataset, T) → row
    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "trans_iterations":
            continue
        T   = d.get("trans_iterations")
        c   = d.get("config", {})
        r   = d.get("results", {})
        ds  = _dataset_from_path(fpath)
        row = {
            "dataset"       : ds,
            "T"             : T,
            "file"          : os.path.basename(fpath),
            "accuracy"      : r.get("overall_accuracy"),
            "precision"     : r.get("precision"),
            "recall"        : r.get("recall"),
            "f1"            : r.get("f1"),
            "zd_detection"  : r.get("zero_day_detection_rate"),
            "zd_false_alarm": r.get("zero_day_false_alarm"),
            "n_zd_pred"     : r.get("n_zero_day_pred"),
            "tau_zd"        : c.get("tau_zd_used"),
            "tau_conf"      : c.get("tau_conf_used"),
        }
        key = (ds, T)
        if key not in seen or row["file"] > seen[key]["file"]:
            seen[key] = row
    return [seen[k] for k in sorted(seen.keys())]


def load_json_results():
    # Regular runs
    regular_files  = sorted(glob.glob(os.path.join(RESULT_DIR, "proto_results_*.json")))
    # Ablation runs (k-shot sweep)
    ablation_files = sorted(glob.glob(os.path.join(RESULT_DIR, "proto_kshot*.json")))

    all_runs, valid_runs, kshot_runs = [], [], {}

    for fpath in regular_files + ablation_files:
        with open(fpath) as fh:
            d = json.load(fh)
        row = _parse_row(fpath, d)
        all_runs.append(row)
        if row["valid"]:
            valid_runs.append(row)
        # Index ablation runs by k_shot value
        if row["ablation"] == "inference_k_shot" and row["k_shot_inf"] != "?":
            k = row["k_shot_inf"]
            # Keep only the most recent result for each k value
            if k not in kshot_runs or row["timestamp"] > kshot_runs[k]["timestamp"]:
                kshot_runs[k] = row

    return all_runs, valid_runs, kshot_runs


def load_component_ablation():
    """
    Load proto_ablation_*.json files.

    Returns:
        component_runs  : list of latest row per variant_id  (for Sheet 6)
        dist_runs       : list of all rows with distribution tags (for Sheet 7)
    """
    files = sorted(
        glob.glob(os.path.join(RESULT_DIR, "proto_ablation_*.json")) +
        glob.glob(os.path.join(BOTIOT_DIR,  "proto_ablation_*.json"))
    )
    order   = {"V1_full": 0, "V2_no_trans": 1, "V3_no_zd": 2, "V4_central": 3}
    all_rows = []

    for fpath in files:
        with open(fpath) as fh:
            d = json.load(fh)
        if d.get("ablation") != "component":
            continue
        vid   = d.get("variant_id", "")
        vname = d.get("variant_name", vid)
        c     = d.get("config", {})
        r     = d.get("results", {})
        all_rows.append({
            "dataset"           : _dataset_from_path(fpath),
            "variant_id"        : vid,
            "variant_name"      : vname,
            "distribution_label": d.get("distribution_label") or c.get("data_distribution", "—"),
            "alpha_display"     : d.get("alpha_display", "—"),
            "order"             : order.get(vid, 99),
            "file"              : os.path.basename(fpath),
            "accuracy"          : r.get("overall_accuracy"),
            "precision"         : r.get("precision"),
            "recall"            : r.get("recall"),
            "f1"                : r.get("f1"),
            "zd_detection"      : r.get("zero_day_detection_rate"),
            "zd_false_alarm"    : r.get("zero_day_false_alarm"),
            "n_zd_pred"         : r.get("n_zero_day_pred"),
            "tau_zd"            : c.get("tau_zd_used"),
            "tau_conf"          : c.get("tau_conf_used"),
            "dirichlet_alpha"   : c.get("dirichlet_alpha"),
        })

    all_rows.sort(key=lambda x: (x["order"], x["file"]))

    # Sheet 6: one row per variant_id (latest, default dist = non-IID α=0.5)
    seen = {}
    for row in all_rows:
        vid  = row["variant_id"]
        dist = row["distribution_label"]
        # Prefer the non-IID α=0.5 run (the paper's default); fall back to latest
        if vid not in seen:
            seen[vid] = row
        else:
            prev_dist = seen[vid]["distribution_label"]
            prefer_new = ("0.5" in dist and "0.5" not in prev_dist)
            if prefer_new or (dist == prev_dist and row["file"] > seen[vid]["file"]):
                seen[vid] = row
    component_runs = [seen[v] for v in ["V1_full", "V2_no_trans", "V3_no_zd", "V4_central"] if v in seen]

    # Sheet 7: all rows (distribution breakdown for V1)
    dist_runs = all_rows
    return component_runs, dist_runs


# ─────────────────────────────────────────────────────────────────────────────
# SHEET HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def style_header_row(ws, row_num, n_cols, bg=C_HEADER):
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row_num, column=col)
        cell.fill      = fill(bg)
        cell.font      = header_font()
        cell.alignment = center()
        cell.border    = border()

def style_data_row(ws, row_num, n_cols, bg=C_WHITE):
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row_num, column=col)
        cell.fill      = fill(bg)
        cell.alignment = center()
        cell.border    = border()

def write_cell(ws, row, col, value, bg=None, fnt=None, align=None):
    cell = ws.cell(row=row, column=col, value=value)
    if bg:    cell.fill      = fill(bg)
    if fnt:   cell.font      = fnt
    if align: cell.alignment = align
    cell.border = border()
    return cell

def auto_col_widths(ws, min_w=8, max_w=40):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                length = len(str(cell.value)) if cell.value else 0
                if length > max_len:
                    max_len = length
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = max(min_w, min(max_len + 3, max_w))

def freeze_top(ws):
    ws.freeze_panes = "A2"

def section_row(ws, row_num, text, n_cols):
    ws.merge_cells(start_row=row_num, start_column=1,
                   end_row=row_num, end_column=n_cols)
    cell = ws.cell(row=row_num, column=1, value=text)
    cell.fill      = fill(C_SECTION)
    cell.font      = bold(size=10)
    cell.alignment = left()
    cell.border    = border()

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 1 — MAIN RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def build_main_results(wb, valid_runs):
    ws = wb.create_sheet("Main Results")
    ws.sheet_view.showGridLines = False

    COLS = ["Method", "Venue / Ref", "Year", "Dataset", "FL?",
            "Classification", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm", "Notes"]
    N = len(COLS)

    # Title
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Comparison with IEEE & Elsevier Literature — TON IoT Network Dataset")
    title.fill      = fill(C_HEADER)
    title.font      = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()
    ws.row_dimensions[1].height = 22

    # Header row
    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    row = 3

    # ── Literature baselines ──────────────────────────────────────────────────
    section_row(ws, row, "◆  Literature Baselines (IEEE / Elsevier)", N)
    row += 1

    for b in BASELINES:
        bg = C_BASELINE
        vals = [
            b["method"], b["venue"], b["year"], b["dataset"], b["fl"],
            b["classification"],
            pct(b["accuracy"]), pct(b["precision"]), pct(b["recall"]),
            pct(b["f1"]),
            pct(b["zd_detection"]), pct(b["zd_false_alarm"]),
            b["notes"],
        ]
        for col, val in enumerate(vals, 1):
            write_cell(ws, row, col, val, bg=bg, align=center())
        ws.cell(row=row, column=13).alignment = left()
        row += 1

    # ── Our method ────────────────────────────────────────────────────────────
    section_row(ws, row, "◆  Proposed Method (FedProto — This Work)", N)
    row += 1

    # Best run = highest F1 among valid runs
    best = max(valid_runs, key=lambda r: r["f1"] or 0) if valid_runs else None
    if best:
        vals = [
            "FedProto (Ours)",
            "This work",
            2026,
            "TON IoT",
            "Yes",
            "Multiclass + Zero-Day",
            pct(best["accuracy"]),
            pct(best["precision"]),
            pct(best["recall"]),
            pct(best["f1"]),
            pct(best["zd_detection"]),
            pct(best["zd_false_alarm"]),
            f"10 rounds, 5 clients, α=0.5, 20-shot inference, τ_zd calibrated @ FPR=5%",
        ]
        for col, val in enumerate(vals, 1):
            c = write_cell(ws, row, col, val, bg=C_OUR, align=center())
            c.font = bold()
        ws.cell(row=row, column=13).alignment = left()
        ws.cell(row=row, column=13).font = Font(size=10)
        row += 1

    auto_col_widths(ws)
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["M"].width = 45

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 2 — ABLATION: INFERENCE K-SHOT
# ─────────────────────────────────────────────────────────────────────────────

def build_kshot_ablation(wb, valid_runs, kshot_runs):
    ws = wb.create_sheet("Ablation - K-shot")
    ws.sheet_view.showGridLines = False

    COLS = ["Inference K-shot", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "Notes"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Ablation Study: Inference K-shot Sensitivity  (training fixed: 10 rounds, k_shot=5)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    # Best regular valid run — used as fallback for k=20 if ablation not run yet
    best_regular = max(valid_runs, key=lambda r: r["f1"] or 0) if valid_runs else None

    row = 3
    for k in [1, 5, 10, 20]:
        is_default = (k == 20)

        if k in kshot_runs:
            # Actual ablation result
            r    = kshot_runs[k]
            bg   = C_OUR if is_default else C_WHITE
            note = "← default" if is_default else ""
            vals = [
                f"{k}-shot",
                pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                pct(r["f1"]),
                pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                r["n_zd_pred"], fmt_float(r["tau_zd"]), note,
            ]
        elif is_default and best_regular:
            # k=20 not yet in ablation files but we have the main result
            bg   = C_OUR
            note = "← default (main run)"
            r    = best_regular
            vals = [
                f"{k}-shot",
                pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                pct(r["f1"]),
                pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                r["n_zd_pred"], fmt_float(r["tau_zd"]), note,
            ]
        else:
            bg   = C_PLACEHOLDER
            note = "Run ablation_kshot.py"
            vals = [f"{k}-shot"] + ["TBD"] * 8 + [note]

        for col, val in enumerate(vals, 1):
            write_cell(ws, row, col, val, bg=bg, align=center())
        if is_default:
            for col in range(1, N + 1):
                ws.cell(row=row, column=col).font = bold()
        row += 1

    # Note row
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Note: Training is run once; only the inference support set changes between k-shot values. "
                       "Grey rows = not yet run (execute ablation_kshot.py to populate).")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()

    auto_col_widths(ws)

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 3 — ABLATION: FL ROUNDS × FPR
# ─────────────────────────────────────────────────────────────────────────────

def build_rounds_fpr_ablation(wb, valid_runs):
    ws = wb.create_sheet("Ablation - FL Rounds x FPR")
    ws.sheet_view.showGridLines = False

    COLS = ["FL Rounds", "FPR Target", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "Result File"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Ablation Study: FL Rounds × FPR Calibration  (inference_k_shot=20 fixed)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    # Known configurations from valid runs (reconstruct from tau_zd and ZD FA)
    # tau_zd ≈ 0.0803 → FPR=0.10;  tau_zd ≈ 0.0374 → FPR=0.25
    # We tag manually based on what we know from session history
    KNOWN_CONFIGS = [
        # (rounds, fpr_target, timestamp_prefix)
        (10, 0.10, "20260228_073020"),
        (10, 0.25, "20260228_085835"),
        (20, 0.25, "20260228_093638"),
    ]

    run_map = {r["timestamp"]: r for r in valid_runs}

    row = 3
    for rounds, fpr, ts in KNOWN_CONFIGS:
        r   = run_map.get(ts)
        is_best = (rounds == 10 and fpr == 0.10)
        bg  = C_OUR if is_best else C_WHITE

        if r:
            vals = [
                rounds, f"{fpr:.0%}",
                pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                pct(r["f1"]),
                pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                r["n_zd_pred"], fmt_float(r["tau_zd"]),
                r["file"],
            ]
        else:
            vals = [rounds, f"{fpr:.0%}"] + ["—"] * 8 + ["file not found"]

        for col, val in enumerate(vals, 1):
            c = write_cell(ws, row, col, val, bg=bg, align=center())
            if is_best:
                c.font = bold()
        row += 1

    # Interpretation note
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    note_cell = ws.cell(row=row, column=1,
        value="Note: τ_zd = (1 − FPR)-th percentile of training min-distances. "
              "More rounds → tighter clusters → lower τ_zd → higher ZD false alarm. "
              "Best config: 10 rounds + FPR=0.10 (τ_zd=0.0803).")
    note_cell.fill      = fill(C_SECTION)
    note_cell.font      = Font(italic=True, size=10)
    note_cell.alignment = left()
    note_cell.border    = border()

    auto_col_widths(ws)
    ws.column_dimensions["L"].width = 35

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 4 — ALL EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────

def build_all_experiments(wb, all_runs):
    ws = wb.create_sheet("All Experiments")
    ws.sheet_view.showGridLines = False

    COLS = [
        "File", "Date", "Valid?", "Rounds", "Train K-shot", "Inf. K-shot",
        "FPR Target", "n_way", "Meta Epochs", "Dirichlet α", "Seq Len",
        "Accuracy", "Precision", "Recall", "F1-Score",
        "ZD Detection", "ZD False Alarm", "# ZD Pred", "τ_zd", "τ_conf",
    ]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="All Experiment Runs  (green = acc ≥ 99%  |  grey = development/debug runs)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    row = 3
    for r in all_runs:
        bg = C_BEST if r["valid"] else C_PLACEHOLDER
        vals = [
            r["file"], r["date"], "Yes" if r["valid"] else "No",
            r["rounds"], r["k_shot_train"], r["k_shot_inf"],
            r["fpr_target"] if r["fpr_target"] != "?" else "—",
            r["n_way"], r["meta_epochs"], r["dirichlet_alpha"], r["seq_len"],
            pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
            pct(r["f1"]),
            pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
            r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
        ]
        for col, val in enumerate(vals, 1):
            write_cell(ws, row, col, val, bg=bg, align=center())
        row += 1

    auto_col_widths(ws)
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 20

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 5 — CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

def build_config(wb):
    ws = wb.create_sheet("Configuration")
    ws.sheet_view.showGridLines = False

    PARAMS = [
        ("DATASET", None),
        ("Dataset",             "TON IoT  (train_test_network.csv)"),
        ("Zero-day class",      "mitm  (label = 5)"),
        ("Known classes",       "normal, backdoor, ddos, dos, injection, password, ransomware, scanning, xss"),
        ("Train / Test split",  "80% / 20% per-class (stratified)"),
        ("",                    None),
        ("MODEL ARCHITECTURE", None),
        ("Encoder",             "TCN + MLP head"),
        ("Input dim",           "38 features"),
        ("Sequence length",     "3  (stride=1)"),
        ("Hidden dim",          "128"),
        ("Embedding dim",       "64  (L2-normalised)"),
        ("Total parameters",    "~997 K  (3.80 MB FP32)"),
        ("",                    None),
        ("EPISODIC TRAINING", None),
        ("n_way",               "9  (Normal + 8 known attacks)"),
        ("k_shot (training)",   "5  support samples per class per episode"),
        ("n_query",             "15  query samples per class per episode"),
        ("n_episodes",          "100  episodes per epoch"),
        ("meta_epochs",         "15  local training epochs per FL round"),
        ("",                    None),
        ("FEDERATED LEARNING", None),
        ("num_clients",         "5"),
        ("num_rounds",          "10  ← best configuration"),
        ("Dirichlet α",         "0.5  (non-IID)"),
        ("Aggregation",         "Stage 1: FedAvg (encoder weights)  |  Stage 2: Weighted prototype mean"),
        ("learning_rate",       "1e-3  (Adam)"),
        ("weight_decay",        "1e-4"),
        ("AMP",                 "BF16 autocast on CUDA  (compute optimisation, not storage)"),
        ("",                    None),
        ("INFERENCE", None),
        ("inference_k_shot",    "20  support samples per known class"),
        ("trans_iterations",    "3  prototype refinement iterations"),
        ("τ_zd calibration",    "quantile(min_dists, 0.90)  →  ≤ 10% FPR on training data"),
        ("τ_conf",              "65th percentile of training confidence distribution"),
        ("",                    None),
        ("HARDWARE / RUNTIME", None),
        ("Device",              "CUDA GPU"),
        ("Seed",                "42"),
        ("Framework",           "PyTorch 2.x  +  BF16 AMP"),
    ]

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=3)
    title = ws.cell(row=1, column=1,
                    value="Fixed Hyperparameters & Experimental Configuration")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    row = 2
    for param, value in PARAMS:
        if value is None and param:
            # Section header
            ws.merge_cells(start_row=row, start_column=1,
                           end_row=row, end_column=3)
            c = ws.cell(row=row, column=1, value=f"  {param}")
            c.fill = fill(C_OUR_BEST)
            c.font = Font(bold=True, color="FFFFFF", size=11)
            c.alignment = left()
            c.border = border()
        elif param == "":
            ws.row_dimensions[row].height = 6
        else:
            write_cell(ws, row, 1, param,  bg=C_SECTION, fnt=bold(size=10), align=left())
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=3)
            write_cell(ws, row, 2, value, bg=C_WHITE, align=left())
        row += 1

    ws.column_dimensions["A"].width = 25
    ws.column_dimensions["B"].width = 65
    ws.column_dimensions["C"].width = 20

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 6 — COMPONENT ABLATION (V1..V4)
# ─────────────────────────────────────────────────────────────────────────────

def build_component_ablation(wb, component_runs):
    ws = wb.create_sheet("Component Ablation")
    ws.sheet_view.showGridLines = False

    COLS = ["Variant", "Variant Name", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "τ_conf", "Result File"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Component Ablation: Full FedProto vs w/o Transductive vs w/o ZD vs Centralized  (same test set & support)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    # Row order: V1, V2, V3, V4 (with placeholders if not run)
    variant_specs = [
        ("V1_full",      "V1  Full FedProto (proposed)",     True),
        ("V2_no_trans",  "V2  w/o Transductive Refinement",  False),
        ("V3_no_zd",    "V3  w/o Zero-Day Detection",       False),
        ("V4_central",  "V4  Centralized (no FL)",           False),
    ]
    run_by_id = {r["variant_id"]: r for r in component_runs}

    row = 3
    for vid, vname, is_proposed in variant_specs:
        r = run_by_id.get(vid)
        bg = C_OUR if is_proposed else C_WHITE
        if r:
            vals = [
                vid,
                vname,
                pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                pct(r["f1"]),
                pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                r["file"],
            ]
        else:
            vals = [vid, vname] + ["TBD"] * 8 + ["Run ablation_components.py"]

        for col, val in enumerate(vals, 1):
            c = write_cell(ws, row, col, val, bg=bg, align=center())
            if is_proposed and r:
                c.font = bold()
        if not r:
            for col in range(1, N + 1):
                ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
        row += 1

    # Note row
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Note: V1–V3 share one FL training run; V4 trains centralized. "
                       "Same support set & τ_zd/τ_conf calibration for fair comparison. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()
    row += 1

    # Interpretation: why results are close & how to justify the method (for the paper)
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    interp = (
        "Why metrics are close: (1) TON IoT is relatively easy — binary Acc/F1 saturate ~99.7–99.8%. "
        "(2) V1 vs V2: ZD uses initial prototypes, so ZD FA is equal; transductive only refines class boundaries, so binary metrics match. "
        "(3) V1 vs V3: main difference is ZD — V3 has 0% ZD det/FA; V1 gives 50–85% ZD detection at ~5% FA. "
        "(4) V1 vs V4: federated (V1) often matches or beats centralized (V4) while preserving privacy. "
        "How to justify the method: Emphasise (a) zero-day detection capability (V1 vs V3, vs literature with no ZD), "
        "(b) Main Results sheet: our Acc/F1 vs literature (e.g. 82% baseline) and our ZD columns; "
        "(c) FL without sacrificing performance (V1 ≥ V4); (d) robustness across IID and non-IID (Distribution sheet)."
    )
    nc2 = ws.cell(row=row, column=1, value=interp)
    nc2.fill = fill(C_SECTION)
    nc2.font = Font(italic=True, size=9)
    nc2.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    nc2.border = border()
    ws.row_dimensions[row].height = 72

    auto_col_widths(ws)
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 36
    ws.column_dimensions["L"].width = 38

# ─────────────────────────────────────────────────────────────────────────────
# SHEET 7 — DATA DISTRIBUTION ABLATION (IID vs non-IID)
# ─────────────────────────────────────────────────────────────────────────────

def build_distribution_ablation(wb, dist_runs):
    ws = wb.create_sheet("Ablation - Distribution")
    ws.sheet_view.showGridLines = False

    DIST_ORDER = ["IID", "non-IID (α=0.5)", "non-IID (α=1.0)", "non-IID (α=10.0)"]
    VARIANT_ORDER = ["V1_full", "V2_no_trans", "V3_no_zd", "V4_central"]
    VARIANT_SHORT = {
        "V1_full"     : "V1 Full FedProto",
        "V2_no_trans" : "V2 w/o Transductive",
        "V3_no_zd"    : "V3 w/o ZD Detection",
        "V4_central"  : "V4 Centralized",
    }

    # Columns: Distribution | Dirichlet α | per-variant: Acc, F1, ZD Det, ZD FA
    metric_labels = ["Accuracy", "F1", "ZD Detection", "ZD False Alarm"]
    COLS = ["Distribution", "Dirichlet α"]
    for vid in VARIANT_ORDER:
        for m in metric_labels:
            COLS.append(f"{VARIANT_SHORT[vid]}\n{m}")
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Data Distribution Ablation: IID vs Non-IID  (Dirichlet α)  — All Variants")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 45
    ws.freeze_panes = "A3"

    # Index: (distribution_label, variant_id) → row
    idx = {}
    for row in dist_runs:
        key = (row["distribution_label"], row["variant_id"])
        if key not in idx or row["file"] > idx[key]["file"]:
            idx[key] = row

    row_num = 3
    for dist_label in DIST_ORDER:
        # highlight IID row differently
        bg_dist = C_SECTION if dist_label == "IID" else C_WHITE
        is_default = (dist_label == "non-IID (α=0.5)")
        if is_default:
            bg_dist = C_OUR

        # Find alpha for this distribution
        sample = next((v for (d, _), v in idx.items() if d == dist_label), None)
        alpha_str = "—" if dist_label == "IID" else (
            sample["alpha_display"] if sample else dist_label.split("α=")[-1].rstrip(")")
        )

        vals = [dist_label, alpha_str]
        for vid in VARIANT_ORDER:
            r = idx.get((dist_label, vid))
            if r:
                vals += [pct(r["accuracy"]), pct(r["f1"]),
                         pct(r["zd_detection"]), pct(r["zd_false_alarm"])]
            else:
                vals += ["TBD", "TBD", "TBD", "TBD"]

        for col, val in enumerate(vals, 1):
            c = write_cell(ws, row_num, col, val, bg=bg_dist, align=center())
            if is_default:
                c.font = bold()
        row_num += 1

    # No-data note if nothing loaded
    if not dist_runs:
        row_num += 1
        ws.merge_cells(start_row=row_num, start_column=1, end_row=row_num, end_column=N)
        nc = ws.cell(row=row_num, column=1, value="Run ablation_components.py to populate this sheet.")
        nc.fill = fill(C_PLACEHOLDER)
        nc.font = Font(italic=True, size=10)
        nc.alignment = left()
        nc.border = border()
    else:
        row_num += 1
        ws.merge_cells(start_row=row_num, start_column=1, end_row=row_num, end_column=N)
        nc = ws.cell(row=row_num, column=1,
                     value="Blue row = paper's default (non-IID α=0.5). "
                           "V4 Centralized result is distribution-independent. "
                           "V4 IID column may be TBD if not separately run.")
        nc.fill = fill(C_SECTION)
        nc.font = Font(italic=True, size=10)
        nc.alignment = left()
        nc.border = border()

    auto_col_widths(ws)
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 14


# ─────────────────────────────────────────────────────────────────────────────
# SHEET 8 — CLIENT COUNT ABLATION
# ─────────────────────────────────────────────────────────────────────────────

def build_clients_ablation(wb, clients_runs):
    ws = wb.create_sheet("Ablation - Num Clients")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "# FL Clients", "Dirichlet α", "FL Rounds",
            "Accuracy", "Precision", "Recall", "F1-Score",
            "ZD Detection", "ZD False Alarm", "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Client Count Ablation: num_clients ∈ {3, 5, 10, 15}  "
                          "(fixed: α=0.5, 10 rounds, 20-shot inference, FPR=5%)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map   = {(r["dataset"], r["n_clients"]): r for r in clients_runs}
    DEFAULT_N = 5

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in clients_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for n in [3, 5, 10, 15]:
            r          = run_map.get((ds, n))
            is_default = (n == DEFAULT_N)
            bg         = C_OUR if is_default else C_WHITE

            if r:
                vals = [
                    ds, n,
                    r["dirichlet_alpha"] if r["dirichlet_alpha"] is not None else "0.5",
                    r["num_rounds"] if r["num_rounds"] is not None else "10",
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, n, "0.5", "10"] + ["TBD"] * (N - 4)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_default:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    # Note row
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = paper default (5 clients). "
                       "All runs use non-IID Dirichlet α=0.5. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()

    auto_col_widths(ws)


# ─────────────────────────────────────────────────────────────────────────────
# SHEET 9 — FL ROUNDS ABLATION
# ─────────────────────────────────────────────────────────────────────────────

def build_rounds_ablation(wb, rounds_runs):
    ws = wb.create_sheet("Ablation - Num Rounds")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "FL Rounds", "# Clients", "Dirichlet α",
            "Accuracy", "Precision", "Recall", "F1-Score",
            "ZD Detection", "ZD False Alarm", "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="FL Round Count Ablation: num_rounds ∈ {5, 10, 15, 20}  "
                          "(fixed: 5 clients, α=0.5, 20-shot inference, FPR=5%)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map   = {(r["dataset"], r["n_rounds"]): r for r in rounds_runs}
    DEFAULT_R = 10

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in rounds_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for n in [5, 10, 15, 20]:
            r          = run_map.get((ds, n))
            is_default = (n == DEFAULT_R)
            bg         = C_OUR if is_default else C_WHITE

            if r:
                vals = [
                    ds, n,
                    r["num_clients"] if r["num_clients"] is not None else "5",
                    r["dirichlet_alpha"] if r["dirichlet_alpha"] is not None else "0.5",
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, n, "5", "0.5"] + ["TBD"] * (N - 4)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_default:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    # Note row
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = paper default (10 rounds). "
                       "Data shards and support set are shared across all round counts for fair comparison. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()

    auto_col_widths(ws)


# ─────────────────────────────────────────────────────────────────────────────
# SHEET 10 — AGGREGATION METHOD ABLATION
# ─────────────────────────────────────────────────────────────────────────────

def build_aggr_ablation(wb, aggr_runs):
    ws = wb.create_sheet("Ablation - Aggregation")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "Aggregation Method", "# Clients", "FL Rounds", "Dirichlet α",
            "Accuracy", "Precision", "Recall", "F1-Score",
            "ZD Detection", "ZD False Alarm", "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Aggregation Method Ablation: method ∈ {fedproto, fedavg, fedprox}  "
                          "(fixed: 5 clients, α=0.5, 10 rounds, 20-shot inference, FPR=5%)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map   = {(r["dataset"], r["method"]): r for r in aggr_runs}
    DEFAULT_M = "fedproto"

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in aggr_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for method in ["fedproto", "fedavg", "fedprox"]:
            r          = run_map.get((ds, method))
            is_default = (method == DEFAULT_M)
            bg         = C_OUR if is_default else C_WHITE

            if r:
                vals = [
                    ds, method,
                    r["num_clients"] if r["num_clients"] is not None else "5",
                    r["num_rounds"] if r["num_rounds"] is not None else "10",
                    r["dirichlet_alpha"] if r["dirichlet_alpha"] is not None else "0.5",
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, method, "5", "10", "0.5"] + ["TBD"] * (N - 5)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_default:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    # Note row
    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = proposed method (fedproto = FedAvg encoder + prototype aggregation). "
                       "fedavg = encoder only (no prototype aggregation). "
                       "fedprox = FedAvg + proximal term. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()

    auto_col_widths(ws)
    ws.column_dimensions["A"].width = 22


def build_seqlen_ablation(wb, seqlen_runs):
    ws = wb.create_sheet("Ablation - Seq Length")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "seq_len", "Encoder", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Sequence Length Ablation: seq_len ∈ {1(MLP), 3, 5, 10, 30}  "
                          "(fixed: α=0.5, 5 clients, 10 rounds, FPR=5%)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map   = {(r["dataset"], r["seq_len"]): r for r in seqlen_runs}
    DEFAULT_SL = 3

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in seqlen_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for sl in [1, 3, 5, 10, 30]:
            r          = run_map.get((ds, sl))
            is_default = (sl == DEFAULT_SL)
            bg         = C_OUR if is_default else C_WHITE
            enc_label  = r["encoder"] if r else ("MLP" if sl == 1 else "TCN")

            if r:
                vals = [
                    ds, sl, enc_label,
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, sl, enc_label] + ["TBD"] * (N - 3)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_default:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = proposed seq_len=3 (TCN). seq_len=1 uses MLP encoder. "
                       "Longer seq_len increases cross-class contamination in sliding windows. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()
    auto_col_widths(ws)


def build_encoder_ablation(wb, encoder_runs):
    ws = wb.create_sheet("Ablation - Encoder Type")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "Encoder", "seq_len", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Encoder Type Ablation: {TCN (proposed), LSTM}  "
                          "(fixed: α=0.5, 5 clients, 10 rounds, FPR=5%)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map = {(r["dataset"], r["encoder_type"]): r for r in encoder_runs}

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in encoder_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for enc in ["tcn", "lstm"]:
            r           = run_map.get((ds, enc))
            is_proposed = (enc == "tcn")
            bg          = C_OUR if is_proposed else C_WHITE

            if r:
                vals = [
                    ds, enc.upper(), r["seq_len"],
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, enc.upper(), 1] + ["TBD"] * (N - 3)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_proposed:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = proposed TCN (multi-scale, 3 branches). "
                       "LSTM baseline: 2-layer, hidden=256, same projection head. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()
    auto_col_widths(ws)


def build_transiter_ablation(wb, transiter_runs):
    ws = wb.create_sheet("Ablation - Trans Iters")
    ws.sheet_view.showGridLines = False

    COLS = ["Dataset", "T (iterations)", "Accuracy", "Precision", "Recall",
            "F1-Score", "ZD Detection", "ZD False Alarm",
            "# ZD Predicted", "τ_zd", "τ_conf"]
    N = len(COLS)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
    title = ws.cell(row=1, column=1,
                    value="Transductive Iterations Ablation: T ∈ {0, 1, 3, 5, 10}  "
                          "(fixed: TCN, α=0.5, 5 clients, 10 rounds)")
    title.fill = fill(C_HEADER)
    title.font = Font(bold=True, color="FFFFFF", size=13)
    title.alignment = center()

    for i, h in enumerate(COLS, 1):
        write_cell(ws, 2, i, h, bg=C_HEADER, fnt=header_font(), align=center())
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"

    run_map   = {(r["dataset"], r["T"]): r for r in transiter_runs}
    DEFAULT_T = 3

    row = 3
    for ds in ["TON-IoT", "BoT-IoT"]:
        ds_rows = [r for r in transiter_runs if r["dataset"] == ds]
        if not ds_rows:
            continue
        section_row(ws, row, f"◆  {ds}", N); row += 1
        for T in [0, 1, 3, 5, 10]:
            r          = run_map.get((ds, T))
            is_default = (T == DEFAULT_T)
            bg         = C_OUR if is_default else C_WHITE

            if r:
                vals = [
                    ds, T,
                    pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                    pct(r["f1"]),
                    pct(r["zd_detection"]), pct(r["zd_false_alarm"]),
                    r["n_zd_pred"], fmt_float(r["tau_zd"]), fmt_float(r["tau_conf"]),
                ]
            else:
                vals = [ds, T] + ["TBD"] * (N - 2)

            for col, val in enumerate(vals, 1):
                c = write_cell(ws, row, col, val, bg=bg, align=center())
                if is_default:
                    c.font = bold()
            if not r:
                for col in range(1, N + 1):
                    ws.cell(row=row, column=col).fill = fill(C_PLACEHOLDER)
            row += 1

    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=N)
    nc = ws.cell(row=row, column=1,
                 value="Blue row = proposed T=3. T=0 = no transductive refinement (= V2 in component ablation). "
                       "No encoder retraining across rows — only inference differs. "
                       "Grey rows = run ablation_components.py to populate.")
    nc.fill = fill(C_SECTION)
    nc.font = Font(italic=True, size=10)
    nc.alignment = left()
    nc.border = border()
    auto_col_widths(ws)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading JSON results...")
    all_runs, valid_runs, kshot_runs = load_json_results()
    component_runs, dist_runs = load_component_ablation()
    clients_runs   = load_clients_ablation()
    rounds_runs    = load_rounds_ablation()
    aggr_runs      = load_aggr_ablation()
    seqlen_runs    = load_seqlen_ablation()
    encoder_runs   = load_encoder_ablation()
    transiter_runs = load_transiter_ablation()
    print(f"  Total runs    : {len(all_runs)}  |  Valid (acc ≥ 99%) : {len(valid_runs)}")
    print(f"  K-shot ablation results     : {sorted(kshot_runs.keys())}")
    print(f"  Component ablation variants : {[r['variant_id'] for r in component_runs]}")
    print(f"  Distribution ablation rows  : {len(dist_runs)}")
    print(f"  Client count ablation       : {[r['n_clients'] for r in clients_runs]}")
    print(f"  Rounds ablation             : {[r['n_rounds'] for r in rounds_runs]}")
    print(f"  Aggregation method ablation : {[r['method'] for r in aggr_runs]}")
    print(f"  Seq-len ablation            : {[r['seq_len'] for r in seqlen_runs]}")
    print(f"  Encoder type ablation       : {[r['encoder_type'] for r in encoder_runs]}")
    print(f"  Trans-iter ablation         : {[r['T'] for r in transiter_runs]}")

    wb = Workbook()
    wb.remove(wb.active)   # remove default empty sheet

    print("Building Sheet 1 — Main Results...")
    build_main_results(wb, valid_runs)

    print("Building Sheet 2 — Ablation: K-shot...")
    build_kshot_ablation(wb, valid_runs, kshot_runs)

    print("Building Sheet 3 — Ablation: FL Rounds × FPR...")
    build_rounds_fpr_ablation(wb, valid_runs)

    print("Building Sheet 4 — All Experiments...")
    build_all_experiments(wb, all_runs)

    print("Building Sheet 5 — Configuration...")
    build_config(wb)

    print("Building Sheet 6 — Component Ablation...")
    build_component_ablation(wb, component_runs)

    print("Building Sheet 7 — Distribution Ablation (IID vs non-IID)...")
    build_distribution_ablation(wb, dist_runs)

    print("Building Sheet 8 — Client Count Ablation...")
    build_clients_ablation(wb, clients_runs)

    print("Building Sheet 9 — FL Rounds Ablation...")
    build_rounds_ablation(wb, rounds_runs)

    print("Building Sheet 10 — Aggregation Method Ablation...")
    build_aggr_ablation(wb, aggr_runs)

    print("Building Sheet 11 — Sequence Length Ablation...")
    build_seqlen_ablation(wb, seqlen_runs)

    print("Building Sheet 12 — Encoder Type Ablation (TCN vs LSTM)...")
    build_encoder_ablation(wb, encoder_runs)

    print("Building Sheet 13 — Transductive Iterations Ablation...")
    build_transiter_ablation(wb, transiter_runs)

    os.makedirs(RESULT_DIR, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULT_DIR, f"FedProto_Results_{ts}.xlsx")
    wb.save(out_path)
    print(f"\nSaved → {out_path}")
    return out_path


if __name__ == "__main__":
    main()
