from IPython.display import display

# Cell 2
import os, sys, glob, random, zipfile, importlib, warnings
sys.dont_write_bytecode = True   # keep the folder free of __pycache__ files
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score
from sklearn.utils.validation import check_is_fitted

warnings.filterwarnings("ignore", category=FutureWarning)

# Reproducibility: one seed used everywhere
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# Output folders
OUTPUT_DIR = Path("person1_deliverables")
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Are we running inside Google Colab?
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

sns.set_theme(style="whitegrid")
CLASS_COLORS = {"Normal": "#2a9d8f", "Outlier": "#e76f51"}
CLASS_NAMES = {0: "Normal", 1: "Outlier"}

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__)
print("Running in Colab:", IN_COLAB, "| random seed:", RANDOM_STATE)

# Cell 4
# ---- Label mapping (ASSUMPTIONS, to be confirmed with the doctor) -------------
#   normal -> 0, outlier -> 1, attack -> 1 (labelled attacks are anomalous)
#   bot    -> None = excluded initially (automation is not automatically malicious)
LABEL_MAPPING = {
    "normal": 0,
    "outlier": 1,
    "attack": 1,
    "bot": None,
}

# ---- The nine common behavioural features (kept in the agreed order) ---------
NUMERIC_FEATURES = [
    "inter_api_access_duration(sec)", "api_access_uniqueness", "sequence_length(count)",
    "vsession_duration(min)", "num_sessions", "num_users", "num_unique_apis",
]
CATEGORICAL_FEATURES = ["ip_type", "source"]
FEATURES = [
    "inter_api_access_duration(sec)", "api_access_uniqueness", "sequence_length(count)",
    "vsession_duration(min)", "ip_type", "num_sessions", "num_users", "num_unique_apis", "source",
]
TARGET = "classification"           # final target column name (0 = Normal, 1 = Outlier)

# ---- Columns that must NOT be passed to the classifiers ---------------------
EXCLUDED_FROM_X = ["Unnamed: 0", "_id", "behavior"]   # + every target column

# ---- If two records share the same features but have DIFFERENT labels --------
# False = keep them but put them in the same group (default); True = drop them.
DROP_CONFLICTING_FEATURE_GROUPS = False

print("Number of features:", len(FEATURES), "| numeric:", len(NUMERIC_FEATURES), "| categorical:", len(CATEGORICAL_FEATURES))

# Cell 6
def find_csv(keyword):
    matches = sorted(glob.glob(f"*{keyword}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No CSV file containing '{keyword}' found in the current folder.")
    return matches[0]

if IN_COLAB and not (glob.glob("*supervised*.csv") and glob.glob("*remaining*.csv")):
    from google.colab import files
    print("Please upload: supervised_dataset.csv and remaining_behavior_ext.csv")
    files.upload()

path_supervised = find_csv("supervised")
path_remaining = find_csv("remaining")
print("Using:", path_supervised, "and", path_remaining)

raw_supervised = pd.read_csv(path_supervised)   # dataset 1: label column = classification
raw_remaining = pd.read_csv(path_remaining)     # dataset 2: label column = behavior_type

print("Supervised dataset :", raw_supervised.shape)
print("Remaining dataset  :", raw_remaining.shape)

# Cell 8
for name, df in [("SUPERVISED dataset", raw_supervised), ("REMAINING-BEHAVIOUR dataset", raw_remaining)]:
    print("=" * 80)
    print(name, "| rows:", df.shape[0], "| columns:", df.shape[1])
    print("-" * 80)
    print(df.dtypes.to_string())
    print()
    display(df.head(3))

# Cell 10
cols_s, cols_r = list(raw_supervised.columns), list(raw_remaining.columns)
common_cols = [c for c in cols_s if c in cols_r]
only_s = [c for c in cols_s if c not in cols_r]
only_r = [c for c in cols_r if c not in cols_s]

print("Common columns (", len(common_cols), "):", common_cols)
print("Only in supervised :", only_s)
print("Only in remaining  :", only_r)

# The nine agreed features must exist in both files
missing_s = [c for c in FEATURES if c not in cols_s]
missing_r = [c for c in FEATURES if c not in cols_r]
assert not missing_s and not missing_r, (missing_s, missing_r)
print("\nAll nine agreed features exist in both datasets: OK")

dtype_table = pd.DataFrame({
    "feature": FEATURES,
    "dtype_supervised": [str(raw_supervised[c].dtype) for c in FEATURES],
    "dtype_remaining": [str(raw_remaining[c].dtype) for c in FEATURES],
})
dtype_table["same_dtype"] = dtype_table["dtype_supervised"] == dtype_table["dtype_remaining"]
display(dtype_table)

# Cell 12
def quality_report(df, label_col):
    feat_cols = FEATURES
    out = {}
    out["rows"] = len(df)
    out["columns"] = df.shape[1]
    out["missing feature cells"] = int(df[feat_cols].isna().sum().sum())
    out["rows with a missing feature"] = int(df[feat_cols].isna().any(axis=1).sum())
    out["missing label cells"] = int(df[label_col].isna().sum())
    out["exact duplicate rows (all columns, incl. Unnamed: 0)"] = int(df.duplicated().sum())
    out["exact duplicate records (ignoring Unnamed: 0)"] = int(df.drop(columns="Unnamed: 0").duplicated().sum())
    out["repeated _id values"] = int(df["_id"].duplicated().sum())
    out["rows sharing an identical 9-feature combination (extra copies)"] = int(df.duplicated(subset=FEATURES).sum())
    return out

qs = quality_report(raw_supervised, "classification")
qr = quality_report(raw_remaining, "behavior_type")

print("Missing feature cells per column")
print(" supervised:", raw_supervised[FEATURES].isna().sum()[lambda s: s > 0].to_dict())
print(" remaining :", raw_remaining[FEATURES].isna().sum()[lambda s: s > 0].to_dict())
print()
print("IDs shared by both datasets:", len(set(raw_supervised["_id"]) & set(raw_remaining["_id"])))

# Cell 14
print("SUPERVISED  -> column 'classification'")
print(raw_supervised["classification"].value_counts(dropna=False).to_string())
print()
print("REMAINING   -> column 'behavior_type'")
print(raw_remaining["behavior_type"].value_counts(dropna=False).to_string())
print()
for col in ["ip_type", "source"]:
    print(f"--- {col} ---")
    cmp = pd.concat([
        raw_supervised[col].value_counts(dropna=False).rename("supervised"),
        raw_remaining[col].value_counts(dropna=False).rename("remaining"),
    ], axis=1).fillna(0).astype(int)
    display(cmp)

# Cell 16
print("SUPERVISED"); display(raw_supervised[NUMERIC_FEATURES].describe().T.round(4))
print("REMAINING");  display(raw_remaining[NUMERIC_FEATURES].describe().T.round(4))

# Cell 18
comparison = pd.DataFrame({
    "Supervised CSV": {
        "Rows": qs["rows"], "Original columns": qs["columns"],
        "Target column": "classification",
        "Label values": ", ".join(sorted(raw_supervised["classification"].unique())),
        "Normal / Outlier": f"{(raw_supervised['classification']=='normal').sum():,} / {(raw_supervised['classification']=='outlier').sum():,}",
        "Bot / Attack": "not present",
        "Missing feature cells": qs["missing feature cells"],
        "Exact duplicate rows (all columns)": qs["exact duplicate rows (all columns, incl. Unnamed: 0)"],
        "Exact duplicate records (ignoring row index)": qs["exact duplicate records (ignoring Unnamed: 0)"],
        "Repeated _id values": qs["repeated _id values"],
        "Extra identical-feature rows": qs["rows sharing an identical 9-feature combination (extra copies)"],
        "Extra text column": "none",
        "ip_type categories": ", ".join(sorted(raw_supervised["ip_type"].dropna().unique())),
        "source categories": ", ".join(sorted(raw_supervised["source"].dropna().unique())),
    },
    "Remaining-behaviour CSV": {
        "Rows": qr["rows"], "Original columns": qr["columns"],
        "Target column": "behavior_type",
        "Label values": ", ".join(sorted(raw_remaining["behavior_type"].unique())),
        "Normal / Outlier": f"{(raw_remaining['behavior_type']=='normal').sum():,} / {(raw_remaining['behavior_type']=='outlier').sum():,}",
        "Bot / Attack": f"{(raw_remaining['behavior_type']=='bot').sum():,} / {(raw_remaining['behavior_type']=='attack').sum():,}",
        "Missing feature cells": qr["missing feature cells"],
        "Exact duplicate rows (all columns)": qr["exact duplicate rows (all columns, incl. Unnamed: 0)"],
        "Exact duplicate records (ignoring row index)": qr["exact duplicate records (ignoring Unnamed: 0)"],
        "Repeated _id values": qr["repeated _id values"],
        "Extra identical-feature rows": qr["rows sharing an identical 9-feature combination (extra copies)"],
        "Extra text column": "behavior",
        "ip_type categories": ", ".join(sorted(raw_remaining["ip_type"].dropna().unique())),
        "source categories": ", ".join(sorted(raw_remaining["source"].dropna().unique())),
    },
})
display(comparison)

# Cell 21
print("behavior text vs behavior_type in the remaining dataset")
display(pd.crosstab(raw_remaining["behavior"].where(raw_remaining["behavior_type"].isin(["normal", "outlier"]), "(other text)"),
                    raw_remaining["behavior_type"]))
print()
print("Attack records – behaviour text:")
print(raw_remaining.loc[raw_remaining["behavior_type"] == "attack", "behavior"].value_counts().to_string())

# Cell 24
bots = raw_remaining[raw_remaining["behavior_type"] == "bot"].copy()
print("Bot records:", len(bots), "| distinct behaviour strings:", bots["behavior"].nunique())

# Simple keyword groups (descriptive only; this does NOT change any label)
crawler_words = ["googlebot", "bingbot", "bingpreview", "adsbot", "yandexbot", "baiduspider", "duckduckbot",
                 "sogou", "slurp", "facebookexternalhit", "mail.ru", "blexbot", "linkdexbot", "semrushbot",
                 "screaming frog"]
script_words = ["python-requests", "python-urllib"]
monitor_words = ["uptimerobot"]

def bot_group(text):
    t = str(text).lower()
    if any(w in t for w in script_words):
        return "scripted HTTP client (python-requests / urllib)"
    if any(w in t for w in monitor_words):
        return "uptime monitor"
    if any(w in t for w in crawler_words):
        return "search / ads / social / SEO crawler"
    return "other"

bots["bot_group"] = bots["behavior"].map(bot_group)
display(bots["bot_group"].value_counts().rename("records").to_frame())
print("Most common behaviour strings:")
print(bots["behavior"].value_counts().head(8).to_string())

print("\nBot records – feature medians vs the other labels (remaining dataset):")
display(raw_remaining.groupby("behavior_type")[NUMERIC_FEATURES].median().T.round(4))
print("Bot records by ip_type / source:")
display(pd.crosstab(bots["ip_type"], bots["source"]))

# Cell 27
attacks = raw_remaining[raw_remaining["behavior_type"] == "attack"]
print("Attack records:", len(attacks))
display(attacks[["behavior", "source", "ip_type", "sequence_length(count)", "num_sessions", "num_users"]].head(25))
print("Attack records by source:", attacks["source"].value_counts().to_dict())

# Cell 30
tmp = pd.concat([
    raw_supervised.assign(label=raw_supervised["classification"], origin="supervised"),
    raw_remaining.assign(label=raw_remaining["behavior_type"], origin="remaining"),
], ignore_index=True)
tmp = tmp[tmp["label"].isin(["normal", "outlier"])]

medians = tmp.groupby(["label", "origin"])[NUMERIC_FEATURES].median().T
display(medians.round(4))

print("Share of each label by `source` and `ip_type` inside each dataset (rows = origin, source/ip_type):")
for col in ["source", "ip_type"]:
    t = tmp.groupby(["origin", col])["label"].agg(n="size", outlier_share=lambda s: (s == "outlier").mean())
    display(t.round(4))

# Cell 33
PREFIX = {"supervised": "S", "remaining": "R"}

def align_dataset(df, label_col, origin):
    """Return (features, audit) for one dataset. Audit data is NEVER used as model input."""
    audit = pd.DataFrame({
        "row_id": [f"{PREFIX[origin]}{i:05d}" for i in df["Unnamed: 0"]],   # stable, unique row id
        "dataset_origin": origin,
        "original_id": df["_id"].values,
        "original_row_index": df["Unnamed: 0"].values,
        "original_label": df[label_col].astype(str).str.strip().str.lower().values,
        "behavior_description": df["behavior"].values if "behavior" in df.columns else np.nan,
    })
    feats = df[FEATURES].reset_index(drop=True).copy()
    return feats, audit

feats_s, audit_s = align_dataset(raw_supervised, "classification", "supervised")
feats_r, audit_r = align_dataset(raw_remaining, "behavior_type", "remaining")

# --- check for unexpected / missing labels (never silently dropped) ---------------
all_labels = set(audit_s["original_label"]) | set(audit_r["original_label"])
unexpected = sorted(all_labels - set(LABEL_MAPPING))
if unexpected:
    raise ValueError(f"Unexpected labels not in LABEL_MAPPING: {unexpected}")
print("All original labels are covered by LABEL_MAPPING:", sorted(all_labels))

for feats, audit in [(feats_s, audit_s), (feats_r, audit_r)]:
    audit["target"] = audit["original_label"].map(LABEL_MAPPING)      # None -> NaN = excluded
    audit["excluded"] = audit["target"].isna()

mapping_table = (pd.concat([audit_s, audit_r]).groupby(["dataset_origin", "original_label"]).size()
                 .rename("records").reset_index())
mapping_table["binary_target"] = mapping_table["original_label"].map(lambda l: "EXCLUDED" if LABEL_MAPPING[l] is None else LABEL_MAPPING[l])
display(mapping_table)

# Cell 35
# Records removed by the label mapping (bots) – kept for the audit
excluded_records = pd.concat([
    pd.concat([feats_s, audit_s], axis=1)[lambda d: d["excluded"]],
    pd.concat([feats_r, audit_r], axis=1)[lambda d: d["excluded"]],
], ignore_index=True)
excluded_records["removal_reason"] = "label mapped to None (excluded by LABEL_MAPPING)"

keep_s, keep_r = ~audit_s["excluded"], ~audit_r["excluded"]

# ---- the merge itself ---------------------------------------------------------
model_data = pd.concat([feats_s[keep_s], feats_r[keep_r]], axis=0, ignore_index=True)
audit = pd.concat([audit_s[keep_s], audit_r[keep_r]], axis=0, ignore_index=True)
model_data[TARGET] = audit["target"].astype(int).values
audit = audit.drop(columns=["target", "excluded"])

print("Merged shape (model data):", model_data.shape, "-> 9 features + 1 target =", model_data.shape[1], "columns")
print("Audit table shape        :", audit.shape)
print("Columns of model data    :", list(model_data.columns))

# Cell 36
# Compare with the expected values from the project plan
n_norm = int((model_data[TARGET] == 0).sum()); n_out = int((model_data[TARGET] == 1).sum())
expected = {"Supervised records": 1699, "Remaining records": 34423, "Excluded Bot records": 1309,
            "Merged records": 34813, "Normal": 10052, "Outlier": 24761}
actual = {"Supervised records": len(raw_supervised), "Remaining records": len(raw_remaining),
          "Excluded Bot records": len(excluded_records), "Merged records": len(model_data),
          "Normal": n_norm, "Outlier": n_out}
check = pd.DataFrame({"expected (plan)": expected, "verified from CSVs": actual})
check["match"] = check["expected (plan)"] == check["verified from CSVs"]
display(check)
print(f"Class distribution after merge (before duplicate handling): Normal {n_norm:,} ({n_norm/len(model_data):.2%}) | Outlier {n_out:,} ({n_out/len(model_data):.2%})")

# Cell 38
def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.show()

def bar_with_labels(ax, labels, counts, colors, title, ylabel="Number of records"):
    bars = ax.bar(labels, counts, color=colors)
    total = sum(counts)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{c:,}\n({c/total:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_title(title); ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(counts) * 1.25)

# Figure 01: original label distributions (before mapping)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
s_counts = raw_supervised["classification"].value_counts()
bar_with_labels(axes[0], list(s_counts.index), list(s_counts.values), ["#2a9d8f" if l == "normal" else "#e76f51" for l in s_counts.index],
                "Supervised dataset: original 'classification' labels")
axes[0].set_xlabel("Original label")
r_counts = raw_remaining["behavior_type"].value_counts()
col_map = {"normal": "#2a9d8f", "outlier": "#e76f51", "bot": "#8d99ae", "attack": "#6a040f"}
bar_with_labels(axes[1], list(r_counts.index), list(r_counts.values), [col_map[l] for l in r_counts.index],
                "Remaining dataset: original 'behavior_type' labels")
axes[1].set_xlabel("Original label")
fig.suptitle("Original label distributions (before mapping)", y=1.02, fontsize=13)
save_fig("01_label_distribution_original_datasets.png")

# Cell 40
# Figure 02: merged label distribution (binary target, before duplicate handling)
fig, ax = plt.subplots(figsize=(6.5, 4.8))
counts = model_data[TARGET].value_counts().sort_index()
bar_with_labels(ax, [CLASS_NAMES[i] for i in counts.index], list(counts.values), [CLASS_COLORS[CLASS_NAMES[i]] for i in counts.index],
                "Merged dataset: binary target (before duplicate handling)")
ax.set_xlabel("Class (0 = Normal, 1 = Outlier)")
save_fig("02_label_distribution_merged_dataset.png")

# Cell 43
def make_feature_key(df):
    """One text key per record built from its nine features (used only to find identical behaviour)."""
    return df[FEATURES].apply(lambda row: "|".join(map(str, row)), axis=1)

check_df = pd.DataFrame({
    "original_id": audit["original_id"].values,
    "feature_key": make_feature_key(model_data).values,
    "label": model_data[TARGET].values,
    "origin": audit["dataset_origin"].values,
})
print("Merged records before duplicate handling:", len(check_df))

# Cell 45
is_exact_copy = check_df.duplicated(subset=["original_id", "feature_key", "label"], keep="first")
print("Exact duplicate records (same _id + same features + same label):", int(is_exact_copy.sum()))
display(check_df[is_exact_copy].groupby(["origin", "label"]).size().rename("duplicate copies").to_frame())

# Case C: does any repeated _id carry DIFFERENT content or labels?
content_per_id = check_df.groupby("original_id").agg(n_rows=("feature_key", "size"),
                                                      n_contents=("feature_key", "nunique"),
                                                      n_labels=("label", "nunique"))
repeated = content_per_id[content_per_id["n_rows"] > 1]
print("\nIDs that appear more than once:", len(repeated))
print("  ...of which the repeated rows have different features:", int((repeated["n_contents"] > 1).sum()))
print("  ...of which the repeated rows have different labels  :", int((repeated["n_labels"] > 1).sum()))
print("IDs shared between the two original datasets:",
      len(set(audit.loc[audit["dataset_origin"] == "supervised", "original_id"]) &
          set(audit.loc[audit["dataset_origin"] == "remaining", "original_id"])))
print("How many extra copies does the most repeated ID have?", int(repeated["n_rows"].max() - 1) if len(repeated) else 0)

# Cell 46
# Remove the extra copies (keep the first occurrence); store them for the audit
removed_duplicates = pd.concat([model_data[is_exact_copy.values], audit[is_exact_copy.values]], axis=1)
removed_duplicates["removal_reason"] = "exact duplicate record (same _id, features and label); first copy kept"

model_data = model_data[~is_exact_copy.values].reset_index(drop=True)
audit = audit[~is_exact_copy.values].reset_index(drop=True)
check_df = check_df[~is_exact_copy.values].reset_index(drop=True)

print("Records after removing exact duplicates:", len(model_data))
print("Remaining repeated _id values:", int(audit["original_id"].duplicated().sum()))
print(f"Class counts now: Normal {(model_data[TARGET]==0).sum():,} | Outlier {(model_data[TARGET]==1).sum():,}")

# Cell 49
key_stats = check_df.groupby("feature_key").agg(n_records=("original_id", "size"),
                                                n_labels=("label", "nunique"),
                                                n_origins=("origin", "nunique"))
shared = key_stats[key_stats["n_records"] > 1]
print("Feature combinations used by more than one record:", len(shared))
print("Records involved:", int(shared["n_records"].sum()), "| extra copies:", int((shared["n_records"] - 1).sum()))
print("Case D  – combinations with CONFLICTING labels:", int((shared["n_labels"] > 1).sum()))
print("Case E  – combinations present in BOTH original datasets:", int((shared["n_origins"] > 1).sum()))

if (shared["n_labels"] > 1).any():
    print("\nConflicting records:")
    display(check_df[check_df["feature_key"].isin(shared.index[shared["n_labels"] > 1])].sort_values("feature_key"))
    if DROP_CONFLICTING_FEATURE_GROUPS:
        conflict_mask = check_df["feature_key"].isin(shared.index[shared["n_labels"] > 1]).values
        print("Dropping", conflict_mask.sum(), "conflicting records (setting DROP_CONFLICTING_FEATURE_GROUPS=True)")
        model_data = model_data[~conflict_mask].reset_index(drop=True)
        audit = audit[~conflict_mask].reset_index(drop=True)
        check_df = check_df[~conflict_mask].reset_index(drop=True)

# Informational: do any KEPT records share features with an EXCLUDED bot record?
bot_keys = set(make_feature_key(excluded_records))
print("\nKept records whose 9 features equal those of an excluded Bot record:", int(check_df["feature_key"].isin(bot_keys).sum()))

print("\nSize of the repeated-feature groups (records per combination):")
print(shared["n_records"].value_counts().sort_index().rename("number of combinations").to_frame().T.to_string())
print("\nLabels of the 'both datasets' overlap combinations:")
display(check_df[check_df["feature_key"].isin(shared.index[shared["n_origins"] > 1])].groupby(["origin", "label"]).size().rename("records").to_frame())

# Cell 52
n = len(model_data)
parent = list(range(n))          # parent[i] = the group "leader" of record i (starts as itself)

def find(i):
    """Follow parents until we reach the group leader."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]    # shortcut to keep it fast
        i = parent[i]
    return i

def union(i, j):
    """Merge the groups of records i and j."""
    root_i, root_j = find(i), find(j)
    if root_i != root_j:
        parent[root_j] = root_i

first_with_id, first_with_key = {}, {}
for i in range(n):
    rid, key = check_df.at[i, "original_id"], check_df.at[i, "feature_key"]
    if rid in first_with_id:  union(i, first_with_id[rid])      # shares an _id with an earlier record
    else:                     first_with_id[rid] = i
    if key in first_with_key: union(i, first_with_key[key])     # shares identical features
    else:                     first_with_key[key] = i

roots = [find(i) for i in range(n)]
root_to_gid = {r: f"G{k:05d}" for k, r in enumerate(dict.fromkeys(roots))}   # readable ids, in order of appearance
audit["group_id"] = [root_to_gid[r] for r in roots]
audit["group_size"] = audit.groupby("group_id")["group_id"].transform("size")
audit["feature_key"] = check_df["feature_key"].values     # kept only for the split verification below

g = audit.groupby("group_id").agg(size=("group_id", "size"), n_origins=("dataset_origin", "nunique"))
print("Records:", n, "| groups:", len(g))
print("Single-record groups:", int((g["size"] == 1).sum()), "| multi-record groups:", int((g["size"] > 1).sum()))
print("Records inside multi-record groups:", int(g.loc[g["size"] > 1, "size"].sum()))
print("Largest group size:", int(g["size"].max()))
print("Groups containing records from BOTH original datasets:", int((g["n_origins"] > 1).sum()))

# Cell 55
def assign_parts(group_ids, strata_labels, n_parts, seed):
    """Give every record a part number 0..n_parts-1. Records of one group always get the same number."""
    rng = np.random.RandomState(seed)                       # fixed seed -> reproducible
    records = pd.DataFrame({"group": np.asarray(group_ids), "stratum": np.asarray(strata_labels)})
    groups = records.groupby("group").agg(size=("group", "size"), stratum=("stratum", "first"))
    part_of_group = {}
    for stratum, groups_in_stratum in groups.groupby("stratum"):
        order = rng.permutation(len(groups_in_stratum))     # shuffle the groups of this stratum
        names = groups_in_stratum.index.values[order]
        sizes = groups_in_stratum["size"].values[order]
        part_sizes = np.zeros(n_parts)                      # records placed in each part so far
        for name, size in zip(names, sizes):
            target = int(np.argmin(part_sizes))             # the emptiest part
            part_of_group[name] = target
            part_sizes[target] += size
    return records["group"].map(part_of_group).values

strata = model_data[TARGET].map(CLASS_NAMES) + "_" + audit["dataset_origin"]

parts = assign_parts(audit["group_id"], strata, n_parts=5, seed=RANDOM_STATE)
test_idx = np.where(parts == 0)[0]            # part 0  -> about 20 % testing
train_idx = np.where(parts != 0)[0]           # parts 1-4 -> about 80 % training

# Separate inputs X from target y
X_train, y_train = model_data.loc[train_idx, FEATURES], model_data.loc[train_idx, TARGET]
X_test,  y_test  = model_data.loc[test_idx,  FEATURES], model_data.loc[test_idx,  TARGET]

audit["split"] = "train"
audit.loc[test_idx, "split"] = "test"

print("Training set:", X_train.shape, "| Testing set:", X_test.shape)
print(f"Actual split: training {len(X_train)/n:.2%} | testing {len(X_test)/n:.2%}")
dist = pd.DataFrame({
    "train_count": y_train.map(CLASS_NAMES).value_counts(),
    "train_%": (y_train.map(CLASS_NAMES).value_counts(normalize=True) * 100).round(2),
    "test_count": y_test.map(CLASS_NAMES).value_counts(),
    "test_%": (y_test.map(CLASS_NAMES).value_counts(normalize=True) * 100).round(2),
    "all_%": (model_data[TARGET].map(CLASS_NAMES).value_counts(normalize=True) * 100).round(2),
})
display(dist)
print("Records per dataset origin and split:")
display(pd.crosstab(audit["dataset_origin"], audit["split"]))

# Cell 57
tr, te = audit[audit["split"] == "train"], audit[audit["split"] == "test"]
overlap_groups = set(tr["group_id"]) & set(te["group_id"])
overlap_ids    = set(tr["original_id"]) & set(te["original_id"])
overlap_keys   = set(tr["feature_key"]) & set(te["feature_key"])
overlap_rows   = set(tr["row_id"]) & set(te["row_id"])

print("Groups in both train and test          :", len(overlap_groups))
print("Original _id values in both            :", len(overlap_ids))
print("Identical feature combinations in both :", len(overlap_keys))
print("Row ids in both                        :", len(overlap_rows))
assert not (overlap_groups or overlap_ids or overlap_keys or overlap_rows), "LEAKAGE: overlap between train and test!"
assert len(train_idx) + len(test_idx) == n and not (set(train_idx) & set(test_idx))
print("\n✔ No overlap between training and testing records.")

# Cell 59
audit["suggested_cv_fold"] = np.nan
fold_of_train = assign_parts(audit.loc[train_idx, "group_id"], strata.loc[train_idx], n_parts=5, seed=RANDOM_STATE)
audit.loc[train_idx, "suggested_cv_fold"] = fold_of_train

fold_table = (audit[audit["split"] == "train"].assign(target=model_data[TARGET])
              .groupby("suggested_cv_fold").agg(records=("row_id", "size"), outlier_share=("target", "mean")))
fold_table["outlier_share"] = (fold_table["outlier_share"] * 100).round(2)
display(fold_table)

# no group may be in two different validation folds
folds_per_group = audit[audit["split"] == "train"].groupby("group_id")["suggested_cv_fold"].nunique()
assert (folds_per_group == 1).all()
print("✔ Every group sits in exactly one validation fold.")

# Cell 61
split_counts = (pd.DataFrame({"split": ["Training"] * len(y_train) + ["Testing"] * len(y_test),
                              "class": list(y_train.map(CLASS_NAMES)) + list(y_test.map(CLASS_NAMES))})
                .groupby(["split", "class"]).size().unstack())
fig, ax = plt.subplots(figsize=(7.5, 5))
split_counts[["Normal", "Outlier"]].loc[["Training", "Testing"]].plot(kind="bar", ax=ax, color=[CLASS_COLORS["Normal"], CLASS_COLORS["Outlier"]], rot=0)
for container in ax.containers:
    for bar in container:
        h = bar.get_height()
        split_total = split_counts.loc["Training" if bar.get_x() < 0.5 else "Testing"].sum()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h):,}\n({h/split_total:.1%})", ha="center", va="bottom", fontsize=9)
ax.set_title("Class counts in the training and testing sets")
ax.set_xlabel("Data split"); ax.set_ylabel("Number of records"); ax.set_ylim(0, split_counts.values.max() * 1.25)
ax.legend(title="Class")
save_fig("03_train_test_class_counts.png")

# Cell 64
# 8.1 Data types – can every numeric column be read as numbers?
print("8.1 Data types / non-numeric entries in numeric columns")
rows = []
for col in NUMERIC_FEATURES:
    converted = pd.to_numeric(X_train[col], errors="coerce")
    rows.append({"feature": col, "dtype": str(X_train[col].dtype), "non-numeric entries": int(converted.isna().sum() - X_train[col].isna().sum())})
display(pd.DataFrame(rows))

# 8.2 Missing values
print("8.2 Missing values")
miss = pd.DataFrame({"train_missing": X_train.isna().sum(), "test_missing": X_test.isna().sum()})
display(miss[(miss > 0).any(axis=1)] if (miss > 0).any().any() else miss)
print("Rows with any missing value  – train:", int(X_train.isna().any(axis=1).sum()), "| test:", int(X_test.isna().any(axis=1).sum()))
print("Missing categorical cells    – train:", int(X_train[CATEGORICAL_FEATURES].isna().sum().sum()), "| test:", int(X_test[CATEGORICAL_FEATURES].isna().sum().sum()))
rows_missing_train = X_train.isna().any(axis=1)
print("Class of the training rows with missing values:", y_train[rows_missing_train].map(CLASS_NAMES).value_counts().to_dict())

# 8.3 Infinite values
print("\n8.3 Infinite values – train:", int(np.isinf(X_train[NUMERIC_FEATURES]).sum().sum()), "| test:", int(np.isinf(X_test[NUMERIC_FEATURES]).sum().sum()))

# Cell 65
# 8.4 Invalid or impossible values (checked on the training data)
checks = {
    "negative values (any numeric feature)": int((X_train[NUMERIC_FEATURES] < 0).sum().sum()),
    "api_access_uniqueness outside (0, 1]": int(((X_train["api_access_uniqueness"] <= 0) | (X_train["api_access_uniqueness"] > 1)).sum()),
    "num_sessions < 1": int((X_train["num_sessions"] < 1).sum()),
    "num_users < 1": int((X_train["num_users"] < 1).sum()),
    "non-whole numbers in num_sessions / num_users / num_unique_apis": int(sum((X_train[c].dropna() % 1 != 0).sum() for c in ["num_sessions", "num_users", "num_unique_apis"])),
}
display(pd.Series(checks, name="records").to_frame())

zero_counts = (X_train[NUMERIC_FEATURES] == 0).sum()
print("Zero values per feature (possible for very short activity):"); display(zero_counts[zero_counts > 0].rename("zeros").to_frame())
print("Records where num_users > num_sessions (unusual – meaning of the two counts is undocumented):",
      int((X_train["num_users"] > X_train["num_sessions"]).sum()), "of", len(X_train))

# 8.5 Categorical consistency
print("\n8.5 Categorical values")
for col in CATEGORICAL_FEATURES:
    tv, sv = sorted(X_train[col].dropna().unique()), sorted(X_test[col].dropna().unique())
    no_stray_spaces = (X_train[col].dropna() == X_train[col].dropna().str.strip()).all()
    print(f"{col}: train {tv} | test {sv} | no stray spaces in train: {no_stray_spaces} | distinct spellings ignoring case: {X_train[col].dropna().str.lower().nunique()} (= {X_train[col].nunique()} exact)")
    print(f"   categories in TEST but not in TRAIN: {sorted(set(sv) - set(tv))}")

# Cell 68
PREPROCESSING_SOURCE = r'''"""
preprocessing.py  --  Person 1 deliverable (API Anomaly Detection project)

Reusable, UNFITTED preprocessing configurations for the five classifiers.

    Configuration A (scaled)   -> Logistic Regression, SVM, KNN
    Configuration B (unscaled) -> Decision Tree, Random Forest

IMPORTANT (data leakage):
    Every object returned here is UNFITTED. Fitting happens only when you call
    .fit() on TRAINING data -- ideally inside each cross-validation fold by
    putting the preprocessor and the model in one sklearn Pipeline.
    Never fit on the test set.

Quick example for Person 2
--------------------------
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from preprocessing import load_split, build_scaled_preprocessor

    data = load_split("path/to/folder")
    model = Pipeline([
        ("prep", build_scaled_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    # use data["groups_train"] with a group-aware CV splitter, or the
    # pre-computed data["cv_fold_train"] (see README.md)

NOTE: if you save a fitted pipeline with joblib, keep this file importable
(same folder or on PYTHONPATH) when you load it again, because the pipeline
refers to the helper function `_infinite_to_nan` defined below.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Feature schema (the nine agreed model inputs) and target
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "inter_api_access_duration(sec)",
    "api_access_uniqueness",
    "sequence_length(count)",
    "vsession_duration(min)",
    "num_sessions",
    "num_users",
    "num_unique_apis",
]
CATEGORICAL_FEATURES = ["ip_type", "source"]

# Column order used in merged_dataset.csv / train.csv / test.csv
ALL_FEATURES = [
    "inter_api_access_duration(sec)",
    "api_access_uniqueness",
    "sequence_length(count)",
    "vsession_duration(min)",
    "ip_type",
    "num_sessions",
    "num_users",
    "num_unique_apis",
    "source",
]
TARGET = "classification"  # 0 = Normal, 1 = Outlier
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Small stateless helper (learns nothing from data, so it cannot leak)
# ---------------------------------------------------------------------------
def _infinite_to_nan(values):
    """Turn +inf / -inf into NaN so the imputer can handle them."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isinf(values), np.nan, values)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _numeric_pipeline(scaled):
    steps = [
        ("inf_to_nan", FunctionTransformer(_infinite_to_nan, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median")),  # median learned from training data only
    ]
    if scaled:
        steps.append(("scaler", StandardScaler()))  # mean/std learned from training data only
    return Pipeline(steps)


def _categorical_pipeline():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore": a category never seen in training
            # (e.g. google_bot) becomes all zeros instead of raising an error.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def build_preprocessor(scaled=True, include_source=True):
    """
    Return a NEW, UNFITTED ColumnTransformer.

    scaled=True          -> Configuration A (adds StandardScaler)
    scaled=False         -> Configuration B (no scaling)
    include_source=False -> drops the 'source' feature (for the with/without
                            source comparison recommended in the README)

    Columns that are not listed (for example accidental ID columns) are
    dropped by remainder="drop".
    """
    categorical = CATEGORICAL_FEATURES if include_source else ["ip_type"]
    return ColumnTransformer(
        transformers=[
            ("num", _numeric_pipeline(scaled), NUMERIC_FEATURES),
            ("cat", _categorical_pipeline(), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_scaled_preprocessor(include_source=True):
    """Configuration A: impute + scale numbers, impute + one-hot categories."""
    return build_preprocessor(scaled=True, include_source=include_source)


def build_unscaled_preprocessor(include_source=True):
    """Configuration B: impute numbers (no scaling), impute + one-hot categories."""
    return build_preprocessor(scaled=False, include_source=include_source)


# Which configuration each of the five algorithms should use
PREPROCESSOR_FOR_MODEL = {
    "Logistic Regression": "scaled",
    "SVM": "scaled",
    "KNN": "scaled",
    "Decision Tree": "unscaled",
    "Random Forest": "unscaled",
}


# ---------------------------------------------------------------------------
# Loading helper
# ---------------------------------------------------------------------------
def load_split(folder="."):
    """
    Load train.csv, test.csv and split_metadata.csv from `folder`.

    Returns a dict with X/y for train and test, plus group ids, dataset origin
    and the suggested CV fold (all taken from split_metadata.csv, which must
    NEVER be used as model input).

    train.csv / test.csv have exactly the 9 features + target. Their rows are in
    the same order as the matching rows of split_metadata.csv; this function
    checks that alignment using the target column.
    """
    folder = Path(folder)
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    meta = pd.read_csv(folder / "split_metadata.csv")

    meta_train = meta[meta["split"] == "train"].reset_index(drop=True)
    meta_test = meta[meta["split"] == "test"].reset_index(drop=True)

    assert len(meta_train) == len(train), "train.csv and split_metadata.csv are not aligned"
    assert len(meta_test) == len(test), "test.csv and split_metadata.csv are not aligned"
    assert (meta_train[TARGET].values == train[TARGET].values).all(), "train labels misaligned"
    assert (meta_test[TARGET].values == test[TARGET].values).all(), "test labels misaligned"

    return {
        "X_train": train[ALL_FEATURES],
        "y_train": train[TARGET],
        "groups_train": meta_train["group_id"],
        "origin_train": meta_train["dataset_origin"],
        "cv_fold_train": meta_train["suggested_cv_fold"].astype(int),
        "X_test": test[ALL_FEATURES],
        "y_test": test[TARGET],
        "groups_test": meta_test["group_id"],
        "origin_test": meta_test["dataset_origin"],
    }
'''

(OUTPUT_DIR / "preprocessing.py").write_text(PREPROCESSING_SOURCE, encoding="utf-8")
sys.path.insert(0, str(OUTPUT_DIR.resolve()))
import preprocessing
importlib.reload(preprocessing)
print("preprocessing.py written and imported. Features:", preprocessing.ALL_FEATURES == FEATURES)

# Cell 70
from preprocessing import build_scaled_preprocessor, build_unscaled_preprocessor

prep_scaled = build_scaled_preprocessor()
prep_unscaled = build_unscaled_preprocessor()

for name, prep in [("Configuration A (scaled)", prep_scaled), ("Configuration B (unscaled)", prep_unscaled)]:
    try:
        check_is_fitted(prep)
        print(name, "-> FITTED (this would be wrong!)")
    except NotFittedError:
        print(name, "-> not fitted ✔")

print("\nConfiguration A:")
prep_scaled

# Cell 72
demo = clone(prep_scaled).fit(X_train)           # fitted on TRAINING data only

imputer = demo.named_transformers_["num"].named_steps["imputer"]
scaler = demo.named_transformers_["num"].named_steps["scaler"]
learned = pd.DataFrame({
    "median learned from TRAIN": imputer.statistics_,
    "median of X_train (check)": X_train[NUMERIC_FEATURES].median().values,
    "median of X_test (NOT used)": X_test[NUMERIC_FEATURES].median().values,
    "scaler mean (train)": scaler.mean_,
}, index=NUMERIC_FEATURES)
display(learned.round(4))
assert np.allclose(imputer.statistics_, X_train[NUMERIC_FEATURES].median().values, equal_nan=True)
print("✔ Imputation statistics equal the TRAINING medians, not the test medians.")

Xt_train, Xt_test = demo.transform(X_train), demo.transform(X_test)
names = list(demo.get_feature_names_out())
print("\nTransformed shapes – train:", Xt_train.shape, "| test:", Xt_test.shape)
print("Output feature names:", names)
print("NaN left after preprocessing – train:", int(np.isnan(Xt_train).sum()), "| test:", int(np.isnan(Xt_test).sum()))
print("Training numeric columns after scaling: mean ≈", np.round(Xt_train[:, :7].mean(), 6), "| std ≈", np.round(Xt_train[:, :7].std(), 3))

# Unknown category handling
new_row = X_test.iloc[[0]].copy(); new_row["ip_type"] = "brand_new_category"
print("\nUnknown ip_type handled without error. One-hot part of the row:", demo.transform(new_row)[0, 7:])

# Cell 74
fold_rows = []
for fold in range(5):
    tr_part = X_train[audit.loc[X_train.index, "suggested_cv_fold"] != fold]
    va_part = X_train[audit.loc[X_train.index, "suggested_cv_fold"] == fold]
    p = clone(prep_scaled).fit(tr_part)                 # fitted on this fold's TRAINING part only
    _ = p.transform(va_part)                            # validation part only transformed
    imp = p.named_transformers_["num"].named_steps["imputer"].statistics_
    sc = p.named_transformers_["num"].named_steps["scaler"].mean_
    fold_rows.append({"fold": fold, "fit rows": len(tr_part), "validation rows": len(va_part),
                      "median(num_sessions)": imp[4], "scaler mean(num_sessions)": round(sc[4], 3),
                      "one-hot columns": len(p.get_feature_names_out())})
display(pd.DataFrame(fold_rows))

for name, prep in [("A", prep_scaled), ("B", prep_unscaled)]:
    try:
        check_is_fitted(prep); print("Configuration", name, "was modified – wrong!")
    except NotFittedError:
        print("Configuration", name, "is still unfitted after the fold demonstration ✔")

# Quick test of Configuration B and of the 'without source' option
b_demo = clone(prep_unscaled).fit(X_train)
nosrc = build_scaled_preprocessor(include_source=False).fit(X_train)
print("\nConfiguration B output columns:", len(b_demo.get_feature_names_out()), "| (A without 'source'):", len(nosrc.get_feature_names_out()))

# Cell 76
def imbalance_table(y, label):
    c = y.value_counts()
    return {"set": label, "Normal": int(c[0]), "Normal %": round(c[0] / len(y) * 100, 2),
            "Outlier": int(c[1]), "Outlier %": round(c[1] / len(y) * 100, 2),
            "majority:minority ratio": round(c.max() / c.min(), 3)}

imb = pd.DataFrame([imbalance_table(model_data[TARGET], "Merged (after duplicate removal)"),
                    imbalance_table(y_train, "Training"), imbalance_table(y_test, "Testing")])
display(imb)

print("Per dataset origin (merged):")
o = model_data[TARGET].groupby(audit["dataset_origin"]).agg(records="size", outlier_share="mean")
o["outlier_share"] = (o["outlier_share"] * 100).round(2)
display(o)

majority_share_train = max(y_train.mean(), 1 - y_train.mean())
majority_share_test = max(y_test.mean(), 1 - y_test.mean())
print(f"A useless classifier that always predicts 'Outlier' would score accuracy = {majority_share_test:.2%} on the test set "
      f"(train: {majority_share_train:.2%}) while detecting 0 % of Normal records.")

# Cell 79
train_eda = X_train.copy()
train_eda[TARGET] = y_train
train_eda["class_name"] = y_train.map(CLASS_NAMES)
train_eda["dataset_origin"] = audit.loc[X_train.index, "dataset_origin"]
print("Training records used for EDA:", len(train_eda))

SHORT = {"inter_api_access_duration(sec)": "inter-API duration (s)", "api_access_uniqueness": "access uniqueness",
         "sequence_length(count)": "sequence length", "vsession_duration(min)": "session duration",
         "num_sessions": "num sessions", "num_users": "num users", "num_unique_apis": "num unique APIs"}

# Cell 81
rows = []
for f in NUMERIC_FEATURES:
    nrm = train_eda.loc[train_eda["class_name"] == "Normal", f].dropna()
    out = train_eda.loc[train_eda["class_name"] == "Outlier", f].dropna()
    rows.append({
        "feature": f,
        "Normal median": nrm.median(), "Outlier median": out.median(),
        "Outlier/Normal median": out.median() / nrm.median() if nrm.median() > 0 else np.nan,
        "Normal Q1–Q3": f"{nrm.quantile(.25):.4g} – {nrm.quantile(.75):.4g}",
        "Outlier Q1–Q3": f"{out.quantile(.25):.4g} – {out.quantile(.75):.4g}",
        "Normal mean": nrm.mean(), "Outlier mean": out.mean(),
    })
class_stats = pd.DataFrame(rows).set_index("feature")
display(class_stats.round(4))

# Cell 84
def positive_only(df, feature):
    pos = df[df[feature] > 0]
    return pos, int((df[feature] <= 0).sum())

fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for ax, f in zip(axes.ravel(), NUMERIC_FEATURES):
    pos, n_zero = positive_only(train_eda, f)
    sns.histplot(data=pos, x=f, hue="class_name", hue_order=["Normal", "Outlier"], palette=CLASS_COLORS,
                 log_scale=True, bins=40, stat="density", common_norm=False, element="step", ax=ax)
    ax.set_title(f"{SHORT[f]}" + (f"  ({n_zero} zeros not shown)" if n_zero else ""), fontsize=11)
    ax.set_xlabel(f"{f} (log scale)"); ax.set_ylabel("Density (per class)")
    if ax is axes.ravel()[0] and ax.get_legend():
        ax.get_legend().set_title("Class")
    elif ax.get_legend():
        ax.get_legend().remove()
axes.ravel()[-1].axis("off")
fig.suptitle("Distributions of the numerical features – training data (each class normalised to density 1)", y=1.01, fontsize=14)
save_fig("04_numeric_histograms_by_class.png")

# Cell 87
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for ax, f in zip(axes.ravel(), NUMERIC_FEATURES):
    pos, n_zero = positive_only(train_eda, f)
    sns.boxplot(data=pos, x="class_name", y=f, hue="class_name", order=["Normal", "Outlier"], hue_order=["Normal", "Outlier"],
                palette=CLASS_COLORS, legend=False, fliersize=1.5, linewidth=1, ax=ax)
    ax.set_yscale("log")
    ax.set_title(SHORT[f] + (f"  ({n_zero} zeros not shown)" if n_zero else ""), fontsize=11)
    ax.set_xlabel("Class"); ax.set_ylabel(f"{f} (log scale)")
axes.ravel()[-1].axis("off")
fig.suptitle("Box plots of numerical features by class – training data", y=1.01, fontsize=14)
save_fig("05_numeric_boxplots_by_class.png")

# Cell 90
sample = pd.concat([d.sample(min(len(d), 4000), random_state=RANDOM_STATE) for _, d in train_eda.groupby("class_name")])
pairs = [("num_sessions", "num_users"), ("inter_api_access_duration(sec)", "api_access_uniqueness"), ("sequence_length(count)", "num_unique_apis")]
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
for ax, (xf, yf) in zip(axes, pairs):
    d = sample[(sample[xf] > 0) & (sample[yf] > 0)]
    sns.scatterplot(data=d, x=xf, y=yf, hue="class_name", hue_order=["Normal", "Outlier"], palette=CLASS_COLORS, s=12, alpha=0.45, linewidth=0, ax=ax)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{SHORT[yf]} vs {SHORT[xf]}"); ax.set_xlabel(f"{xf} (log)"); ax.set_ylabel(f"{yf} (log)")
    ax.legend(title="Class", markerscale=2)
fig.suptitle("Scatter plots of selected feature pairs – training sample", y=1.02, fontsize=14)
save_fig("06_scatter_feature_pairs.png")

# Cell 93
corr_p = train_eda[NUMERIC_FEATURES].corr(method="pearson")
corr_s = train_eda[NUMERIC_FEATURES].corr(method="spearman")
labels = [SHORT[f] for f in NUMERIC_FEATURES]

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, cm, title in [(axes[0], corr_p, "Pearson (linear; sensitive to extreme values)"), (axes[1], corr_s, "Spearman (rank-based; robust to extreme values)")]:
    sns.heatmap(cm.set_axis(labels, axis=0).set_axis(labels, axis=1), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
fig.suptitle("Correlation between numerical features – training data", y=1.0, fontsize=14)
save_fig("07_correlation_heatmaps.png")

def strong_pairs(cm, threshold):
    out = []
    for i, a in enumerate(NUMERIC_FEATURES):
        for b in NUMERIC_FEATURES[i + 1:]:
            if abs(cm.loc[a, b]) >= threshold:
                out.append((a, b, round(cm.loc[a, b], 3)))
    return out

print("Pairs with |Pearson| >= 0.6 :", strong_pairs(corr_p, 0.6))
print("Pairs with |Spearman| >= 0.6:", strong_pairs(corr_s, 0.6))
print("Pairs with |Spearman| >= 0.8:", strong_pairs(corr_s, 0.8))

# Cell 96
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, CATEGORICAL_FEATURES):
    order = list(train_eda[col].value_counts().index)
    sns.countplot(data=train_eda, x=col, hue="class_name", order=order, hue_order=["Normal", "Outlier"], palette=CLASS_COLORS, ax=ax)
    ax.set_yscale("log")
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    ax.set_title(f"Distribution of {col} by class (training data)")
    ax.set_xlabel(col); ax.set_ylabel("Number of records (log scale)"); ax.legend(title="Class")
save_fig("08_categorical_counts_by_class.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, CATEGORICAL_FEATURES):
    ct = pd.crosstab(train_eda[col], train_eda["class_name"])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct[["Normal", "Outlier"]].plot(kind="bar", stacked=True, color=[CLASS_COLORS["Normal"], CLASS_COLORS["Outlier"]], ax=ax, rot=0)
    for i, (cat, total) in enumerate(ct.sum(axis=1).items()):
        ax.text(i, 101, f"n={total:,}", ha="center", fontsize=9)
    ax.set_ylim(0, 112); ax.set_title(f"Class composition within each {col} category")
    ax.set_xlabel(col); ax.set_ylabel("Share of records (%)"); ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.01, 1))
save_fig("09_categorical_class_share.png")

# Cell 99
print("Outlier share (%) by dataset origin and categorical value – training data")
for col in CATEGORICAL_FEATURES:
    t = (train_eda.groupby(["dataset_origin", col])[TARGET].agg(records="size", outlier_pct=lambda s: s.mean() * 100)).round(2)
    print(f"\n{col}"); display(t)

print("Records per dataset origin and class (training):")
display(pd.crosstab(train_eda["dataset_origin"], train_eda["class_name"]))

# Cell 100
# Figure 10: outlier rate by origin for source and ip_type
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
origin_colors = {"supervised": "#457b9d", "remaining": "#f4a261"}
for ax, col in zip(axes, CATEGORICAL_FEATURES):
    cats = list(train_eda[col].value_counts().index)
    width = 0.38
    for k, origin in enumerate(["supervised", "remaining"]):
        sub = train_eda[train_eda["dataset_origin"] == origin].groupby(col)[TARGET].agg(["mean", "size"])
        for i, c in enumerate(cats):
            if c in sub.index:
                rate, size = sub.loc[c, "mean"] * 100, int(sub.loc[c, "size"])
                ax.bar(i + (k - 0.5) * width, rate, width, color=origin_colors[origin], label=origin if i == 0 else None)
                ax.text(i + (k - 0.5) * width, rate + 1, f"{rate:.0f}%\nn={size:,}", ha="center", fontsize=8)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
    ax.set_ylim(0, 125); ax.set_ylabel("Outlier share of records (%)"); ax.set_xlabel(col)
    ax.set_title(f"Outlier share by {col} within each original dataset")
    ax.legend(title="Dataset origin", loc="upper left", bbox_to_anchor=(0.0, 0.93))
save_fig("10_origin_outlier_rate_by_category.png")

# Cell 102
# Figure 11: numeric features by dataset origin and class
fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
for ax, f in zip(axes.ravel(), NUMERIC_FEATURES):
    pos, n_zero = positive_only(train_eda, f)
    sns.boxplot(data=pos, x="dataset_origin", y=f, hue="class_name", order=["supervised", "remaining"], hue_order=["Normal", "Outlier"],
                palette=CLASS_COLORS, fliersize=1, linewidth=1, ax=ax)
    ax.set_yscale("log"); ax.set_title(SHORT[f]); ax.set_xlabel("Dataset origin"); ax.set_ylabel(f"{f} (log)")
    if ax is not axes.ravel()[0]:
        ax.get_legend().remove()
    else:
        ax.legend(title="Class", fontsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Numerical features by dataset origin and class – training data", y=1.01, fontsize=14)
save_fig("11_origin_feature_comparison_by_class.png")

# Cell 105
def feature_auc(df, f):
    d = df[[f, TARGET]].dropna()
    return roc_auc_score(d[TARGET], d[f]) if d[TARGET].nunique() == 2 else np.nan

auc_table = pd.DataFrame({
    "all training": {f: feature_auc(train_eda, f) for f in NUMERIC_FEATURES},
    "supervised only": {f: feature_auc(train_eda[train_eda["dataset_origin"] == "supervised"], f) for f in NUMERIC_FEATURES},
    "remaining only": {f: feature_auc(train_eda[train_eda["dataset_origin"] == "remaining"], f) for f in NUMERIC_FEATURES},
})
auc_table["same direction in both?"] = (np.sign(auc_table["supervised only"] - 0.5) == np.sign(auc_table["remaining only"] - 0.5))
display(auc_table.round(3))

# Figure 12
plot_auc = auc_table[["all training", "supervised only", "remaining only"]].rename(index=SHORT)
fig, ax = plt.subplots(figsize=(12, 5.5))
plot_auc.plot(kind="bar", ax=ax, color=["#555555", "#457b9d", "#f4a261"], rot=30)
ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax.set_ylim(0, 1); ax.set_ylabel("ROC-AUC of the single feature (0.5 = no separation)")
ax.set_xlabel("Numerical feature"); ax.set_title("Univariate class separation of each feature – training data")
ax.legend(title="Records used", loc="upper right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=7)
save_fig("12_univariate_feature_separation.png")

# Cell 108
train_eda["num_users_is_1"] = train_eda["num_users"] == 1
print("Training records: class vs 'num_users == 1'")
display(pd.crosstab(train_eda["num_users_is_1"], train_eda["class_name"], margins=True))
print("By dataset origin:")
display(pd.crosstab([train_eda["dataset_origin"], train_eda["num_users_is_1"]], train_eda["class_name"]))

rule_pred = train_eda["num_users_is_1"].astype(int)          # hand-written rule: 1 user -> Outlier
rule_acc = (rule_pred == train_eda[TARGET]).mean()
print(f"Accuracy of the one-line rule 'num_users == 1 -> Outlier' on TRAINING data: {rule_acc:.4f}")
print("Normal records with num_users == 1:", int(((train_eda['class_name'] == 'Normal') & train_eda['num_users_is_1']).sum()),
      "| Outlier records with num_users > 1:", int(((train_eda['class_name'] == 'Outlier') & ~train_eda['num_users_is_1']).sum()))
print("Smallest num_users among Normal records:", int(train_eda.loc[train_eda['class_name'] == 'Normal', 'num_users'].min()))
train_eda.drop(columns="num_users_is_1", inplace=True)

# A second one-sided pattern, and the numeric ranges per origin and class
more_unique = train_eda["num_unique_apis"] > train_eda["sequence_length(count)"]
print("\nShare of records with num_unique_apis > sequence_length (training), by class (%):")
print((more_unique.groupby(train_eda["class_name"]).mean() * 100).round(2).to_dict())
print("\nMinimum / median / maximum of num_sessions and num_users by dataset origin and class (training):")
display(train_eda.groupby(["dataset_origin", "class_name"])[["num_sessions", "num_users"]].agg(["min", "median", "max"]))

# Cell 110
# Within the SAME class, do the two original files differ? (0.5 = indistinguishable)
rows = {}
for cname in ["Normal", "Outlier"]:
    sub = train_eda[train_eda["class_name"] == cname]
    rows[f"{cname} records: remaining vs supervised"] = {
        f: roc_auc_score((sub.loc[sub[f].notna(), "dataset_origin"] == "remaining").astype(int), sub.loc[sub[f].notna(), f])
        for f in NUMERIC_FEATURES}
display(pd.DataFrame(rows).round(3))

# Cell 113
print("Most common (ip_type, source) combinations and their outlier share:")
combo = (train_eda.groupby(["ip_type", "source"])[TARGET].agg(records="size", outlier_pct=lambda s: s.mean() * 100)
         .sort_values("records", ascending=False))
combo["share_of_training_%"] = combo["records"] / len(train_eda) * 100
display(combo.round(2))

print("\nSimple single-value patterns by class (share of records, %):")
pat = pd.DataFrame({
    "num_sessions == 1": train_eda.groupby("class_name")["num_sessions"].apply(lambda s: (s == 1).mean() * 100),
    "num_users == 1": train_eda.groupby("class_name")["num_users"].apply(lambda s: (s == 1).mean() * 100),
    "num_sessions > 100": train_eda.groupby("class_name")["num_sessions"].apply(lambda s: (s > 100).mean() * 100),
    "ip_type != default": train_eda.groupby("class_name")["ip_type"].apply(lambda s: (s != "default").mean() * 100),
    "source == F": train_eda.groupby("class_name")["source"].apply(lambda s: (s == "F").mean() * 100),
}).T.round(2)
display(pat)

print("\nTypical (median) profile of each class:")
display(train_eda.groupby("class_name")[NUMERIC_FEATURES].median().T.round(4))

# Unusual distributions: skewness and extreme values
skew = train_eda[NUMERIC_FEATURES].skew().rename("skewness")
ratio = (train_eda[NUMERIC_FEATURES].max() / train_eda[NUMERIC_FEATURES].median()).rename("max / median")
display(pd.concat([skew, ratio], axis=1).round(2))

# Cell 122
MODEL_COLUMNS = FEATURES + [TARGET]

# The train/test files and split_metadata must have the same row order
assert np.all(np.diff(train_idx) > 0) and np.all(np.diff(test_idx) > 0)

merged_out = model_data[MODEL_COLUMNS]
train_out = model_data.loc[train_idx, MODEL_COLUMNS]
test_out = model_data.loc[test_idx, MODEL_COLUMNS]

merged_out.to_csv(OUTPUT_DIR / "merged_dataset.csv", index=False)
train_out.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_out.to_csv(OUTPUT_DIR / "test.csv", index=False)

split_metadata = pd.DataFrame({
    "row_id": audit["row_id"],
    "merged_position": audit.index,                 # row number inside merged_dataset.csv (0-based)
    "dataset_origin": audit["dataset_origin"],
    "original_id": audit["original_id"],
    "original_row_index": audit["original_row_index"],
    "original_label": audit["original_label"],
    TARGET: model_data[TARGET],                     # copy of the target, only to check alignment
    "group_id": audit["group_id"],
    "group_size": audit["group_size"],
    "split": audit["split"],
    "suggested_cv_fold": audit["suggested_cv_fold"],
    "stratum": strata,
})
split_metadata.to_csv(OUTPUT_DIR / "split_metadata.csv", index=False)

removed_cols = ["row_id", "dataset_origin", "original_id", "original_row_index", "original_label",
                "behavior_description", "removal_reason"] + FEATURES
removed_records = pd.concat([excluded_records[removed_cols], removed_duplicates[removed_cols]], ignore_index=True)
removed_records.to_csv(OUTPUT_DIR / "removed_records.csv", index=False)

print("merged_dataset.csv :", merged_out.shape)
print("train.csv          :", train_out.shape)
print("test.csv           :", test_out.shape)
print("split_metadata.csv :", split_metadata.shape)
print("removed_records.csv:", removed_records.shape)
print("Columns of train.csv:", list(train_out.columns))

# Cell 124
README_FINDINGS = r'''
* Final data: **34,207 records** (10,052 Normal = 29.39 %, 24,155 Outlier = 70.61 %); train 27,363 / test 6,844; 33,933 record groups; no group, ID or feature-combination overlap between train and test.
* The project plan's "0 exact duplicates" holds only because of the unique row-index column; 606 exact duplicate records were found and removed.
* Bot records are mostly ordinary crawlers (1,204 of 1,309), which supports excluding them. Only 22 Attack records exist.
* **`num_users` almost determines the label in the training data** (all Normal records have >= 2 users; 19,322 of 19,323 Outliers have exactly 1). Expect near-perfect model scores and run ablations without `num_users` / `num_sessions` and without `source`.
* `source` and `ip_type` relate to the label with very different strength in the two files; Normal records of the two files occupy different regions of the feature space. Evaluate per dataset origin.
* `num_sessions` and `num_users` are strongly correlated (Pearson 0.93).
* Class imbalance is moderate (2.40 : 1).
'''

n_bots = len(excluded_records)
n_dups = len(removed_duplicates)
n_final = len(model_data)
tr_n, te_n = len(train_out), len(test_out)
grp = audit.groupby("group_id").size()

readme = f"""# Person 1 deliverables – Data preparation and feature analysis

Project: Machine Learning-Based API Anomaly Detection (supervised binary classification, Normal = 0, Outlier = 1).
Everything here was produced by `01_Data_Preparation.ipynb` (random seed {RANDOM_STATE}).

## 1. Files

| File | What it is |
|---|---|
| `01_Data_Preparation.ipynb` | Full code, explanations, dataset comparison, EDA and conclusions |
| `merged_dataset.csv` | {n_final:,} records x 10 columns (9 features + `classification`). Structural cleaning done; NOT imputed/scaled/encoded |
| `train.csv` / `test.csv` | {tr_n:,} / {te_n:,} records ({tr_n/n_final:.2%} / {te_n/n_final:.2%}); same 10 columns; untransformed |
| `split_metadata.csv` | Audit table aligned with the CSVs (see section 6). **Never a model input** |
| `removed_records.csv` | The {n_bots:,} excluded Bot records and the {n_dups:,} removed duplicate copies, with reasons |
| `preprocessing.py` | Unfitted scaled / unscaled preprocessors and a `load_split()` helper |
| `figures/` | 12 EDA figures (01-12) |

## 2. Label mapping (ASSUMPTIONS - not yet confirmed by the doctor)

| Original label | Dataset | Binary target | Records kept |
|---|---|---|---|
| normal | both | 0 | {int((model_data[TARGET]==0).sum()):,} |
| outlier | both | 1 | {int(((audit["original_label"]=="outlier")).sum()):,} |
| attack | remaining only | 1 | {int(((audit["original_label"]=="attack")).sum()):,} |
| bot | remaining only | excluded | 0 ({n_bots:,} excluded) |

The mapping lives in `LABEL_MAPPING` at the top of the notebook; change it and re-run to try another policy.

## 3. Removed and retained records

* Raw rows: {len(raw_supervised):,} (supervised) + {len(raw_remaining):,} (remaining) = {len(raw_supervised)+len(raw_remaining):,}.
* Excluded Bot records: {n_bots:,}  ->  {len(raw_supervised)+len(raw_remaining)-n_bots:,} merged rows (the figure expected in the plan).
* Removed exact duplicate records: {n_dups:,} (same `_id`, same nine features, same label; first copy kept)  ->  **{n_final:,} final records**.
* Retained but grouped: records that share identical behavioural features with a different `_id`, or that appear in both original files. No label conflicts were found.
* Record groups: {len(grp):,} groups; {int((grp>1).sum())} groups contain more than one record (largest = {int(grp.max())}).
* Note: the CSV files contain no row that is a duplicate across *all* columns only because `Unnamed: 0` is unique; ignoring that index, the duplicates above exist.

## 4. Preprocessing decisions

* Nine model inputs: 7 numeric + `ip_type`, `source`. Excluded: `Unnamed: 0`, `_id`, `behavior` (leaks the label), all target columns.
* Configuration A (scaled) for Logistic Regression / SVM / KNN: infinity->NaN, median imputation, StandardScaler, most-frequent imputation + OneHotEncoder(handle_unknown="ignore").
* Configuration B (unscaled) for Decision Tree / Random Forest: the same without StandardScaler.
* Both are UNFITTED. Fit them only on training data (inside each CV fold). `build_scaled_preprocessor(include_source=False)` drops `source`.
* Extreme values were NOT removed: they may be the anomalous behaviour we want to detect.
* `ip_type` categories `private_ip` and `google_bot` appear only in the remaining dataset; they are kept.

## 5. Instructions for Person 2

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from preprocessing import load_split, build_scaled_preprocessor, build_unscaled_preprocessor

d = load_split("path/to/this/folder")           # X_train, y_train, groups_train, cv_fold_train, X_test, y_test ...

model = Pipeline([("prep", build_scaled_preprocessor()),      # preprocessing is re-fitted inside every fold
                  ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])

cv = PredefinedSplit(d["cv_fold_train"])                      # same group-aware folds for all five models
# search = GridSearchCV(model, param_grid, cv=cv, scoring="f1"); search.fit(d["X_train"], d["y_train"])
```

* Use scaled preprocessing for LR / SVM / KNN and unscaled for Decision Tree / Random Forest.
* Alternatively use `StratifiedGroupKFold(5, shuffle=True, random_state=42)` with `groups=d["groups_train"]`.
* Never fit anything on `X_test`; open it once, after the model is chosen.
* Accuracy alone is not enough: report F1, recall, precision, specificity / false-positive rate, ROC-AUC (and PR-AUC).
* Class imbalance (about {(model_data[TARGET]==1).mean():.0%} Outlier): try `class_weight="balanced"` where supported; if you resample, do it inside training folds only.
* Run a with/without `source` comparison (see findings below). `dataset_origin` in `split_metadata.csv` also allows an original-dataset baseline if the doctor asks for one.
* If you save a fitted pipeline with joblib, keep `preprocessing.py` importable when loading it.

## 6. `split_metadata.csv` columns

`row_id` (stable id, S = supervised, R = remaining) | `merged_position` (row number in `merged_dataset.csv`) | `dataset_origin` | `original_id` | `original_row_index` | `original_label` | `classification` | `group_id` | `group_size` | `split` (train/test) | `suggested_cv_fold` (0-4, train only) | `stratum`.
Rows with `split == "train"` appear in `train.csv` in the same order (likewise for test). Do not confuse the feature `source` (E/F) with `dataset_origin`.

## 7. Key findings (verified in the executed notebook)

{README_FINDINGS}

## 8. Limitations and unresolved decisions

* Bot -> excluded and Attack -> Outlier are assumptions awaiting the doctor's confirmation. Only 22 Attack records exist.
* Whether an extra original-dataset baseline is required is still open (Person 2 to clarify); the metadata supports it.
* The meaning/units of some features (for example `vsession_duration(min)`) are not documented in the CSV files.
* An Outlier label is not a confirmed cyberattack. EDA shows association, not causation or model importance.
"""
(OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
print(readme[:1500], "\n...")

# Cell 126
zip_path = Path("person1_deliverables.zip")
notebook_candidates = [p for p in ["01_Data_Preparation.ipynb"] if Path(p).exists()]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(OUTPUT_DIR.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            zf.write(path, arcname=str(Path("person1_deliverables") / path.relative_to(OUTPUT_DIR)))
    for nb in notebook_candidates:
        zf.write(nb, arcname=f"person1_deliverables/{nb}")

with zipfile.ZipFile(zip_path) as zf:
    names = zf.namelist()
print(f"{zip_path} created with {len(names)} files:")
for nm in names:
    print("  ", nm)
if not notebook_candidates:
    print("\n(Notebook not found next to the data: in Colab use File > Download > Download .ipynb and add it to the ZIP.)")

if IN_COLAB:
    from google.colab import files
    files.download(str(zip_path))

# Cell 128
checks = []
def verify(description, condition):
    assert condition, "FAILED: " + description
    checks.append(description)
    print("✔", description)

# 1-2 datasets compared, exact nine features aligned
verify("Both datasets were compared (columns, dtypes, labels, quality)", len(comparison) > 0 and len(dtype_table) == 9)
verify("Exactly nine common features aligned in both datasets", list(model_data.columns) == FEATURES + [TARGET] and len(FEATURES) == 9)
# 3 labels
verify("Target contains only 0/1 and no missing labels", set(model_data[TARGET].unique()) == {0, 1} and model_data[TARGET].notna().all())
verify("No excluded/unexpected column in model data", not (set(EXCLUDED_FROM_X) & set(model_data.columns)) and "behavior_type" not in model_data.columns)
# 4 vertical merge
verify("Merge was vertical: row count = sum of kept rows before dedup",
       len(model_data) + len(removed_duplicates) == int(keep_s.sum() + keep_r.sum()))
# 5 duplicates
verify("Exact duplicates removed and no repeated _id remains", audit["original_id"].is_unique)
verify("No identical feature combination has conflicting labels", (check_df.groupby("feature_key")["label"].nunique() == 1).all())
# 6 split
verify("Training and testing groups do not overlap", not (set(audit.loc[audit.split == "train", "group_id"]) & set(audit.loc[audit.split == "test", "group_id"])))
verify("No _id and no feature combination appears in both train and test",
       not (set(tr["original_id"]) & set(te["original_id"])) and not (set(tr["feature_key"]) & set(te["feature_key"])))
verify("Split is about 80/20", abs(len(X_train) / n - 0.8) < 0.02)
verify("train.csv and test.csv contain exactly the 10 model columns",
       list(train_out.columns) == MODEL_COLUMNS and list(test_out.columns) == MODEL_COLUMNS)
verify("Exported train/test rows equal merged rows (nothing transformed)",
       train_out.reset_index(drop=True).equals(merged_out.loc[train_idx].reset_index(drop=True)))
# reproducibility
again = assign_parts(audit["group_id"], strata, n_parts=5, seed=RANDOM_STATE)
verify("Split is reproducible with random_state=42", np.array_equal(np.where(again != 0)[0], train_idx) and np.array_equal(np.where(again == 0)[0], test_idx))
# 7 preprocessing after split
verify("Preprocessing configurations are unfitted", all(_ is not None for _ in [prep_scaled, prep_unscaled]) and not hasattr(prep_scaled, "transformers_"))
verify("Imputation statistics come from training data only", np.allclose(imputer.statistics_, X_train[NUMERIC_FEATURES].median().values))
verify("Preprocessing can be fitted independently inside each CV fold", len(fold_rows) == 5)
verify("Metadata aligns with exported files",
       (split_metadata[split_metadata.split == "train"][TARGET].values == train_out[TARGET].values).all()
       and (split_metadata[split_metadata.split == "test"][TARGET].values == test_out[TARGET].values).all())
verify("All EDA figures saved", len(list(FIG_DIR.glob("*.png"))) >= 12)
verify("All deliverable files exist", all((OUTPUT_DIR / f).exists() for f in
       ["merged_dataset.csv", "train.csv", "test.csv", "split_metadata.csv", "removed_records.csv", "preprocessing.py", "README.md"]))
print(f"\nAll {len(checks)} checks passed.")

# Cell 130
summary = pd.Series({
    "Supervised records": len(raw_supervised),
    "Remaining-behaviour records": len(raw_remaining),
    "Excluded Bot records": len(excluded_records),
    "Merged records before duplicate handling": len(raw_supervised) + len(raw_remaining) - len(excluded_records),
    "Exact duplicate copies removed": len(removed_duplicates),
    "Final merged records": len(model_data),
    "  Normal": int((model_data[TARGET] == 0).sum()),
    "  Outlier": int((model_data[TARGET] == 1).sum()),
    "Record groups": audit["group_id"].nunique(),
    "Training records": len(X_train),
    "Testing records": len(X_test),
    "Training %": f"{len(X_train)/n:.2%}",
    "Testing %": f"{len(X_test)/n:.2%}",
    "Train / test group overlap": 0,
}, name="value")
display(summary.to_frame())
