from IPython.display import display

# Cell 2
import os, sys, json, glob, time, random, zipfile, warnings, platform
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit, cross_validate, cross_val_predict, learning_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, make_scorer, roc_curve,
                             precision_recall_curve)
from IPython.display import display

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
random.seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)

FORCE_RERUN = False            # True = ignore cached results and recompute everything

OUT_DIR   = Path("person2_deliverables")
FIG_DIR   = OUT_DIR / "figures"
TAB_DIR   = OUT_DIR / "tables"
CACHE_DIR = OUT_DIR / "cache"
for p in (FIG_DIR, TAB_DIR, CACHE_DIR):
    p.mkdir(parents=True, exist_ok=True)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# Locate Person 1's folder (upload the ZIP in Colab if it is missing)
DATA_DIR = Path("person1_deliverables")
if not DATA_DIR.exists() and IN_COLAB:
    from google.colab import files
    print("Please upload person1_deliverables.zip")
    up = files.upload()
    with zipfile.ZipFile(next(iter(up))) as z:
        z.extractall(".")
assert DATA_DIR.exists(), "Folder 'person1_deliverables' not found next to this notebook."
sys.path.insert(0, str(DATA_DIR.resolve()))
import preprocessing as P          # Person 1's module (unfitted preprocessors + load_split)

sns.set_theme(style="whitegrid")
MODEL_COLORS = {"Logistic Regression": "#4c78a8", "Decision Tree": "#f58518", "Random Forest": "#54a24b",
                "SVM (linear)": "#b279a2", "KNN": "#e45756"}

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

def cached(name, fn):
    # Run fn() once and store the result; re-load it on later runs.
    path = CACHE_DIR / f"{name}.joblib"
    if path.exists() and not FORCE_RERUN:
        return joblib.load(path)
    t0 = time.time(); res = fn(); joblib.dump(res, path)
    print(f"[computed {name} in {time.time()-t0:.0f}s]")
    return res

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__)
print("Random seed:", RANDOM_STATE, "| Colab:", IN_COLAB)

# Cell 4
d = P.load_split(DATA_DIR)
X_train, y_train = d["X_train"], d["y_train"]
X_test,  y_test  = d["X_test"],  d["y_test"]
groups_train, origin_train, origin_test = d["groups_train"], d["origin_train"], d["origin_test"]
folds = d["cv_fold_train"].values
cv = PredefinedSplit(folds)          # same 5 folds for ALL five models

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Features:", list(X_train.columns))
print()
summary = pd.DataFrame({
    "records": [len(y_train), len(y_test)],
    "Normal (0)": [(y_train == 0).sum(), (y_test == 0).sum()],
    "Outlier (1)": [(y_train == 1).sum(), (y_test == 1).sum()],
    "Outlier share": [y_train.mean().round(4), y_test.mean().round(4)],
}, index=["train", "test"])
display(summary)

# --- Handoff checks -----------------------------------------------------------------
assert not set(X_train.columns) & {"_id", "Unnamed: 0", "behavior", "classification"}
assert set(np.unique(folds)) == {0, 1, 2, 3, 4}
# a record group must never appear in two different folds
g2f = pd.DataFrame({"g": groups_train.values, "f": folds}).groupby("g")["f"].nunique()
print("Groups spanning more than one CV fold:", int((g2f > 1).sum()), "(must be 0)")
assert (g2f > 1).sum() == 0
print("\nCV folds (rows = fold):")
display(pd.crosstab(folds, y_train.values, rownames=["fold"], colnames=["class"]).assign(
    outlier_share=lambda t: (t[1] / (t[0] + t[1])).round(4)))
print("Training rows by dataset origin:", origin_train.value_counts().to_dict(), "| test:", origin_test.value_counts().to_dict())

# Cell 6
def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp)

def get_scores(est, X):
    # Return (score, method, default_threshold). Probability if the model has one, else the SVM margin.
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1], "predict_proba", 0.5
    return est.decision_function(X), "decision_function", 0.0

def metrics_from_scores(y, score, thr):
    y = np.asarray(y); pred = (score > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "specificity": tn / (tn + fp),
            "fpr": fp / (fp + tn), "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
           "specificity": make_scorer(specificity_score), "roc_auc": "roc_auc", "pr_auc": "average_precision"}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                 "specificity": "Specificity", "fpr": "FPR", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}

# Cell 8
MODELS = {
    "Logistic Regression": dict(scaled=True,
        clf=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        grid={"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "Decision Tree": dict(scaled=False,
        clf=DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        grid={"clf__max_depth": [2, 3, 5, 8, 12, None], "clf__min_samples_leaf": [1, 5, 20],
              "clf__criterion": ["gini", "entropy"]}),
    "Random Forest": dict(scaled=False,
        clf=RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
        grid={"clf__n_estimators": [100, 300], "clf__max_depth": [8, 16, None], "clf__min_samples_leaf": [1, 5]}),
    "SVM (linear)": dict(scaled=True,
        clf=LinearSVC(dual=False, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE),
        grid={"clf__C": [0.001, 0.01, 0.1, 1, 10]}),
    "KNN": dict(scaled=True,
        clf=KNeighborsClassifier(),
        grid={"clf__n_neighbors": [3, 5, 11, 21, 41], "clf__weights": ["uniform", "distance"]}),
}

def make_pipeline(name, drop=()):
    # Pipeline(prep, clf). `drop` removes features (used only for ablation studies).
    spec = MODELS[name]
    if drop:
        num = [c for c in P.NUMERIC_FEATURES if c not in drop]
        cat = [c for c in P.CATEGORICAL_FEATURES if c not in drop]
        prep = ColumnTransformer([("num", P._numeric_pipeline(spec["scaled"]), num),
                                  ("cat", P._categorical_pipeline(), cat)],
                                 remainder="drop", verbose_feature_names_out=False)
    else:
        prep = P.build_preprocessor(scaled=spec["scaled"])
    return Pipeline([("prep", prep), ("clf", clone(spec["clf"]))])

for n, s in MODELS.items():
    size = int(np.prod([len(v) for v in s["grid"].values()]))
    print(f"{n:20s} scaled={s['scaled']!s:5s}  grid size={size:3d}  -> {size*5} fits")

# Cell 10
def tune(name):
    gs = GridSearchCV(make_pipeline(name), MODELS[name]["grid"], cv=cv, scoring="f1",
                      refit=True, return_train_score=True, n_jobs=1)
    return gs.fit(X_train, y_train)

searches = {}
for n in MODELS:
    searches[n] = cached(f"gs_{n.split()[0].lower()}", lambda n=n: tune(n))

best_params = {n: {k.replace("clf__", ""): v for k, v in s.best_params_.items()} for n, s in searches.items()}
tuning_table = pd.DataFrame({
    "best parameters": {n: str(p) for n, p in best_params.items()},
    "mean CV F1": {n: round(s.best_score_, 4) for n, s in searches.items()},
    "candidates tried": {n: len(s.cv_results_["params"]) for n, s in searches.items()},
})
display(tuning_table)
for n, s in searches.items():
    pd.DataFrame(s.cv_results_).drop(columns=["params"]).to_csv(TAB_DIR / f"tuning_{n.split()[0].lower()}.csv", index=False)

# Cell 12
def run_cv(name):
    return cross_validate(clone(searches[name].best_estimator_), X_train, y_train, cv=cv, scoring=SCORING,
                          return_train_score=True, n_jobs=1)
cv_raw = cached("cv_best", lambda: {n: run_cv(n) for n in MODELS})

def cv_summary(cv_raw):
    rows = {}
    for n, r in cv_raw.items():
        row = {}
        for m in ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc"]:
            v = r[f"test_{m}"]; row[f"{m}_mean"], row[f"{m}_std"] = v.mean(), v.std()
        fpr = 1 - r["test_specificity"]; row["fpr_mean"], row["fpr_std"] = fpr.mean(), fpr.std()
        row["train_f1_mean"] = r["train_f1"].mean(); row["fit_time_s"] = r["fit_time"].mean()
        rows[n] = row
    return pd.DataFrame(rows).T

cvs = cv_summary(cv_raw)
disp = pd.DataFrame({METRIC_LABELS[m]: [f"{cvs.loc[n, m+'_mean']:.4f} ± {cvs.loc[n, m+'_std']:.4f}" for n in cvs.index]
                     for m in ["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "pr_auc"]},
                    index=cvs.index)
print("Validation metrics, mean ± std over the 5 grouped folds (training data only):")
display(disp)
cvs.to_csv(TAB_DIR / "cv_summary.csv")

# Cell 14
rank = cvs.assign(f1_r=cvs["f1_mean"].round(3)).sort_values(["f1_r", "recall_mean", "fpr_mean"], ascending=[False, False, True])
rank["rank"] = range(1, len(rank) + 1)
display(rank[["rank", "f1_mean", "f1_std", "recall_mean", "fpr_mean", "roc_auc_mean"]].round(4))

selected_name = rank.index[0]
best_f1, best_sd = cvs.loc[selected_name, "f1_mean"], cvs.loc[selected_name, "f1_std"]
within = [n for n in cvs.index if cvs.loc[n, "f1_mean"] >= best_f1 - best_sd]
print(f"Selected model: {selected_name}")
print("Models within one standard deviation of the winner's F1 (practically indistinguishable on F1):", within)

selection = {"selected_model": selected_name, "best_params": {k: (None if v is None else v) for k, v in best_params[selected_name].items()},
             "selection_rule": "highest mean grouped-5-fold CV F1 (3 decimals); ties: recall, then FPR",
             "cv_f1_mean": round(best_f1, 4), "cv_f1_std": round(best_sd, 4),
             "written_before_test_set_opened": True}
json.dump(selection, open(OUT_DIR / "selected_model.json", "w"), indent=2, default=str)
print("Saved", OUT_DIR / "selected_model.json")

# Cell 15
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
order = list(rank.index)
for ax, (m, title) in zip(axes, [("f1", "F1 (higher is better)"), ("recall", "Recall (higher is better)"), ("fpr", "False-positive rate (lower is better)")]):
    ax.bar(order, cvs.loc[order, f"{m}_mean"], yerr=cvs.loc[order, f"{m}_std"], capsize=4,
           color=[MODEL_COLORS[n] for n in order], edgecolor="black", linewidth=0.6)
    ax.set_title(title); ax.tick_params(axis="x", rotation=30)
    for i, n in enumerate(order):
        ax.text(i, cvs.loc[n, f"{m}_mean"], f"{cvs.loc[n, f'{m}_mean']:.3f}", ha="center", va="bottom", fontsize=8)
    if m != "fpr": ax.set_ylim(max(0, cvs[f"{m}_mean"].min() - 0.08), 1.02)
fig.suptitle("Model comparison – mean ± std over grouped 5-fold CV (training data only)", y=1.02)
savefig("01_cv_model_comparison")

# Cell 18
gap = pd.DataFrame({"train F1": cvs["train_f1_mean"], "validation F1": cvs["f1_mean"]})
gap["gap (train − val)"] = gap["train F1"] - gap["validation F1"]
display(gap.round(4))

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(gap)); w = 0.38
ax.bar(x - w/2, gap["train F1"], w, label="Training F1", color="#9ecae1", edgecolor="black", linewidth=0.5)
ax.bar(x + w/2, gap["validation F1"], w, label="Validation F1", color="#3182bd", edgecolor="black", linewidth=0.5)
ax.set_xticks(x); ax.set_xticklabels(gap.index, rotation=20); ax.set_ylim(max(0, gap.min().min() - 0.08), 1.02)
ax.set_title("Training vs validation F1 (mean of 5 folds)"); ax.legend(loc="lower right")
savefig("02_train_vs_validation_f1")

# Cell 19
def lc():
    return learning_curve(clone(searches[selected_name].best_estimator_), X_train, y_train, cv=list(cv.split(X_train, y_train)),
                          train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0], scoring="f1", n_jobs=1, shuffle=True, random_state=RANDOM_STATE)
sizes, tr_sc, va_sc = cached("learning_curve_selected", lc)

fig, ax = plt.subplots(figsize=(7, 4))
for sc, lab, col in [(tr_sc, "Training F1", "#e76f51"), (va_sc, "Validation F1", "#2a9d8f")]:
    ax.plot(sizes, sc.mean(1), "o-", label=lab, color=col)
    ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), alpha=0.15, color=col)
ax.set_xlabel("Training records used"); ax.set_ylabel("F1"); ax.set_title(f"Learning curve – {selected_name}")
ax.legend(loc="lower right")
savefig("03_learning_curve_selected_model")

# Cell 20
# Validation F1 against the main hyper-parameter of each model (other parameters at their best value)
def tuning_curve(ax, name, param, log=False):
    res = pd.DataFrame(searches[name].cv_results_)
    best = {k: v for k, v in searches[name].best_params_.items() if k != param}
    mask = np.ones(len(res), bool)
    for k, v in best.items():
        mask &= res["param_" + k].apply(lambda z: z == v if v is not None else z is None).values
    sub = res[mask].copy(); sub["x"] = sub["param_" + param].apply(lambda z: np.inf if z is None else z)
    sub = sub.sort_values("x")
    labels = [str(z) if z is not None else "None" for z in sub["param_" + param]]
    ax.plot(range(len(sub)), sub["mean_train_score"], "o-", label="train", color="#e76f51")
    ax.plot(range(len(sub)), sub["mean_test_score"], "o-", label="validation", color="#2a9d8f")
    ax.set_xticks(range(len(sub))); ax.set_xticklabels(labels, rotation=30)
    ax.set_title(f"{name}: {param.replace('clf__', '')}"); ax.set_ylabel("F1")

fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
for ax, (n, p) in zip(axes, [("Logistic Regression", "clf__C"), ("Decision Tree", "clf__max_depth"), ("Random Forest", "clf__max_depth"),
                             ("SVM (linear)", "clf__C"), ("KNN", "clf__n_neighbors")]):
    tuning_curve(ax, n, p)
axes[0].legend()
savefig("04_tuning_curves")

# Cell 22
def oof_scores(name):
    method = "predict_proba" if hasattr(MODELS[name]["clf"], "predict_proba") else "decision_function"
    s = cross_val_predict(clone(searches[name].best_estimator_), X_train, y_train, cv=cv, method=method, n_jobs=1)
    return s[:, 1] if method == "predict_proba" else s
OOF = cached("oof_scores", lambda: {n: oof_scores(n) for n in MODELS})
THR = {n: (0.5 if hasattr(MODELS[n]["clf"], "predict_proba") else 0.0) for n in MODELS}

fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, n in zip(axes, MODELS):
    cm = confusion_matrix(y_train, (OOF[n] > THR[n]).astype(int), labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax, xticklabels=["Normal", "Outlier"], yticklabels=["Normal", "Outlier"])
    ax.set_title(n); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.suptitle("Out-of-fold confusion matrices (training data, 5 grouped folds)", y=1.03)
savefig("05_oof_confusion_matrices")

rows = []
for n in MODELS:
    for org in ["supervised", "remaining"]:
        m = (origin_train == org).values
        r = metrics_from_scores(y_train[m], OOF[n][m], THR[n]); r.update(model=n, dataset_origin=org, records=int(m.sum())); rows.append(r)
oof_origin = pd.DataFrame(rows).set_index(["model", "dataset_origin"])
display(oof_origin[["records", "f1", "recall", "specificity", "fpr", "roc_auc"]].round(4))
oof_origin.to_csv(TAB_DIR / "oof_metrics_by_origin.csv")

# Cell 24
VARIANTS = {"all 9 features": (), "without source": ("source",), "without num_users": ("num_users",),
            "without num_users + num_sessions": ("num_users", "num_sessions"),
            "without source + num_users + num_sessions": ("source", "num_users", "num_sessions")}

def ablate(name, drop):
    pipe = make_pipeline(name, drop=drop); pipe.set_params(**{f"clf__{k}": v for k, v in best_params[name].items()})
    r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
    return {"f1": r["test_f1"].mean(), "f1_std": r["test_f1"].std(), "recall": r["test_recall"].mean(),
            "fpr": (1 - r["test_specificity"]).mean(), "roc_auc": r["test_roc_auc"].mean()}

def run_ablation():
    return {(n, v): ablate(n, drop) for n in MODELS for v, drop in VARIANTS.items()}
abl = pd.DataFrame(cached("ablation", run_ablation)).T
abl.index.names = ["model", "feature set"]
display(abl.round(4).unstack("feature set")["f1"][list(VARIANTS)].round(4).rename_axis("CV F1"))
abl.to_csv(TAB_DIR / "ablation_cv.csv")

fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
for ax, (m, t) in zip(axes, [("f1", "F1"), ("recall", "Recall"), ("fpr", "False-positive rate")]):
    pv = abl[m].unstack("feature set")[list(VARIANTS)]
    pv.plot(kind="bar", ax=ax, width=0.85, edgecolor="black", linewidth=0.4, legend=(m == "f1"))
    ax.set_title(f"CV {t} by feature set"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20)
    if m != "fpr": ax.set_ylim(max(0.0, pv.values.min() - 0.05), 1.01)
axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(1.7, -0.22), ncol=5)
savefig("06_ablation_feature_sets")

# Cell 26
s = OOF[selected_name]; y = y_train.values
if THR[selected_name] == 0.5:
    grid = np.linspace(0.05, 0.95, 91)
else:
    grid = np.linspace(np.percentile(s, 2), np.percentile(s, 98), 91)
sweep = pd.DataFrame([metrics_from_scores(y, s, t) | {"threshold": t} for t in grid]).set_index("threshold")
opt_thr = sweep["f1"].idxmax()
print(f"Default threshold {THR[selected_name]}: F1={metrics_from_scores(y, s, THR[selected_name])['f1']:.4f}")
print(f"OOF F1-optimal threshold {opt_thr:.3f}: F1={sweep.loc[opt_thr, 'f1']:.4f}, recall={sweep.loc[opt_thr, 'recall']:.4f}, FPR={sweep.loc[opt_thr, 'fpr']:.4f}")

fig, ax = plt.subplots(figsize=(7.5, 4))
for m, c in [("precision", "#4c78a8"), ("recall", "#e45756"), ("f1", "#54a24b"), ("fpr", "#b279a2")]:
    ax.plot(sweep.index, sweep[m], label=METRIC_LABELS[m], color=c)
ax.axvline(THR[selected_name], ls="--", color="black", lw=1, label="default threshold")
ax.set_xlabel("Decision threshold"); ax.set_title(f"Out-of-fold threshold sweep – {selected_name}"); ax.legend()
savefig("07_threshold_sweep_oof")

# Cell 28
from sklearn.tree import export_text
sel_est = searches[selected_name].best_estimator_
tree = sel_est.named_steps["clf"]
print(export_text(tree, feature_names=list(sel_est.named_steps["prep"].get_feature_names_out()), show_weights=False))

chk = pd.DataFrame({"origin": origin_train.values, "class": y_train.map({0: "Normal", 1: "Outlier"}).values,
                    "num_users": np.where(X_train["num_users"].values <= 1, "exactly 1 user", "2+ users")})
display(pd.crosstab([chk["origin"], chk["class"]], chk["num_users"]))
print("num_users range per origin and class (training data):")
display(X_train.assign(origin=origin_train.values, cls=y_train.map({0: "Normal", 1: "Outlier"}).values)
        .groupby(["origin", "cls"])["num_users"].agg(["min", "median", "max"]))

# Cell 30
sel_file = json.load(open(OUT_DIR / "selected_model.json"))
assert sel_file["selected_model"] == selected_name, "selection changed after it was frozen!"
print("Frozen selection:", sel_file["selected_model"], sel_file["best_params"])

final_models = {n: searches[n].best_estimator_ for n in MODELS}     # already refit on the full training set
test_rows, TEST_SCORES = [], {}
for n, est in final_models.items():
    sc, meth, thr = get_scores(est, X_test); TEST_SCORES[n] = (sc, thr)
    r = metrics_from_scores(y_test, sc, thr); r["model"] = n; test_rows.append(r)
test_tab = pd.DataFrame(test_rows).set_index("model")
test_tab.to_csv(TAB_DIR / "test_metrics_all_models.csv")

print(f"\n=== FINAL TEST RESULT – selected model: {selected_name} ===")
display(test_tab.loc[[selected_name], ["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "pr_auc", "TN", "FP", "FN", "TP"]].round(4))
print("Other frozen models on the same test set (reported only, not used for selection):")
display(test_tab[["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "pr_auc"]].round(4))

# Cell 31
# Selected model: confusion matrix
sc, thr = TEST_SCORES[selected_name]
cm = confusion_matrix(y_test, (sc > thr).astype(int), labels=[0, 1])
fig, ax = plt.subplots(figsize=(4.6, 4))
sns.heatmap(cm, annot=np.array([[f"TN\n{cm[0,0]:,}", f"FP\n{cm[0,1]:,}"], [f"FN\n{cm[1,0]:,}", f"TP\n{cm[1,1]:,}"]]), fmt="", cmap="Blues",
            cbar=False, ax=ax, xticklabels=["Normal", "Outlier"], yticklabels=["Normal", "Outlier"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Test confusion matrix\n{selected_name}")
savefig("08_test_confusion_matrix_selected")

# ROC and precision-recall curves for all frozen models
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for n, (sc_n, _) in TEST_SCORES.items():
    lw = 2.8 if n == selected_name else 1.4
    fpr_, tpr_, _ = roc_curve(y_test, sc_n); axes[0].plot(fpr_, tpr_, lw=lw, color=MODEL_COLORS[n], label=f"{n} (AUC {roc_auc_score(y_test, sc_n):.4f})")
    p_, r_, _ = precision_recall_curve(y_test, sc_n); axes[1].plot(r_, p_, lw=lw, color=MODEL_COLORS[n], label=f"{n} (AP {average_precision_score(y_test, sc_n):.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set_xlabel("False-positive rate"); axes[0].set_ylabel("True-positive rate (recall)"); axes[0].set_title("ROC curves – test set")
axes[1].axhline(y_test.mean(), color="k", ls="--", lw=0.8); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision–recall curves – test set")
for ax in axes: ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
axes[0].set_xlim(-0.01, 0.35); axes[0].set_ylim(0.65, 1.01)
savefig("09_test_roc_pr_curves")

# Model comparison on test (all metrics)
metrics_plot = ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc"]
fig, ax = plt.subplots(figsize=(12, 4.2))
w = 0.16
for i, n in enumerate(MODELS):
    ax.bar(np.arange(len(metrics_plot)) + (i - 2) * w, [test_tab.loc[n, m] for m in metrics_plot], w, label=n, color=MODEL_COLORS[n],
           edgecolor="black", linewidth=0.8 if n == selected_name else 0.3)
ax.set_xticks(range(len(metrics_plot))); ax.set_xticklabels([METRIC_LABELS[m] for m in metrics_plot])
ax.set_ylim(max(0, test_tab[metrics_plot].min().min() - 0.05), 1.01); ax.legend(ncol=5, fontsize=8, loc="lower center")
ax.set_title("Frozen models on the untouched test set (selected model outlined)")
savefig("10_test_model_comparison")

# Cell 33
rows = []
sc, thr = TEST_SCORES[selected_name]
for org in ["supervised", "remaining", "all"]:
    m = np.ones(len(y_test), bool) if org == "all" else (origin_test == org).values
    r = metrics_from_scores(y_test[m], sc[m], thr); r.update(dataset_origin=org, records=int(m.sum()), outliers=int(y_test[m].sum())); rows.append(r)
test_origin = pd.DataFrame(rows).set_index("dataset_origin")
display(test_origin[["records", "outliers", "accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "FP", "FN"]].round(4))
test_origin.to_csv(TAB_DIR / "test_metrics_selected_by_origin.csv")

# Cell 35
def baseline():
    m = (origin_train == "supervised").values
    gs = GridSearchCV(make_pipeline(selected_name), MODELS[selected_name]["grid"], cv=PredefinedSplit(folds[m]), scoring="f1", refit=True, n_jobs=1)
    return gs.fit(X_train[m], y_train[m])
gs_base = cached("baseline_original_only", baseline)
print("Original-only training rows:", int((origin_train == "supervised").sum()), "| best params:", gs_base.best_params_, "| CV F1:", round(gs_base.best_score_, 4))

rows = []
for label, est in [("trained on original (supervised) data only", gs_base.best_estimator_), ("trained on merged data (selected model)", final_models[selected_name])]:
    sc_b, _, thr_b = get_scores(est, X_test)
    for org in ["all", "supervised", "remaining"]:
        m = np.ones(len(y_test), bool) if org == "all" else (origin_test == org).values
        r = metrics_from_scores(y_test[m], sc_b[m], thr_b); r.update(training_data=label, test_subset=org, test_records=int(m.sum())); rows.append(r)
base_tab = pd.DataFrame(rows).set_index(["training_data", "test_subset"])
display(base_tab[["test_records", "accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc"]].round(4))
base_tab.to_csv(TAB_DIR / "original_baseline_vs_merged.csv")

fig, ax = plt.subplots(figsize=(8.5, 4))
pv = base_tab["f1"].unstack("training_data")[["trained on original (supervised) data only", "trained on merged data (selected model)"]].loc[["supervised", "remaining", "all"]]
pv.plot(kind="bar", ax=ax, color=["#bdbdbd", "#2a9d8f"], edgecolor="black", linewidth=0.5); ax.set_ylim(max(0, pv.values.min() - 0.1), 1.01)
ax.set_ylabel("Test F1"); ax.set_xlabel("test subset"); ax.tick_params(axis="x", rotation=0); ax.set_title("Original-only baseline vs merged-data model (same test records)")
savefig("11_original_baseline_vs_merged")

# Cell 37
DROP_SHORTCUT = ("num_users", "num_sessions")

def tune_reduced(name):
    gs = GridSearchCV(make_pipeline(name, drop=DROP_SHORTCUT), MODELS[name]["grid"], cv=cv, scoring="f1",
                      refit=True, return_train_score=True, n_jobs=1)
    return gs.fit(X_train, y_train)

red_searches = {}
for n in MODELS:
    red_searches[n] = cached(f"gs_reduced_{n.split()[0].lower()}", lambda n=n: tune_reduced(n))

red_params = {n: {k.replace("clf__", ""): v for k, v in s_.best_params_.items()} for n, s_ in red_searches.items()}
red_cv_raw = cached("cv_reduced", lambda: {n: cross_validate(clone(red_searches[n].best_estimator_), X_train, y_train, cv=cv,
                                                            scoring=SCORING, return_train_score=True, n_jobs=1) for n in MODELS})
red_cvs = cv_summary(red_cv_raw)
red_disp = pd.DataFrame({METRIC_LABELS[m]: [f"{red_cvs.loc[n, m+'_mean']:.4f} ± {red_cvs.loc[n, m+'_std']:.4f}" for n in red_cvs.index]
                         for m in ["precision", "recall", "f1", "fpr", "roc_auc"]}, index=red_cvs.index)
red_disp.insert(0, "best parameters", pd.Series({n: str(p) for n, p in red_params.items()}))
print("Reduced-feature models (no num_users, no num_sessions) – validation metrics, mean ± std over 5 grouped folds:")
display(red_disp)
red_cvs.to_csv(TAB_DIR / "reduced_cv_summary.csv")

red_rank = red_cvs.assign(f1_r=red_cvs["f1_mean"].round(3)).sort_values(["f1_r", "recall_mean", "fpr_mean"], ascending=[False, False, True])
red_name = red_rank.index[0]
print("Secondary (reduced-feature) model selected by the same rule:", red_name)
json.dump({"selected_model": red_name, "best_params": red_params[red_name], "removed_features": list(DROP_SHORTCUT),
           "cv_f1_mean": round(float(red_cvs.loc[red_name, "f1_mean"]), 4), "role": "secondary robustness experiment, not the primary model",
           "written_before_test_set_opened": True}, open(OUT_DIR / "selected_model_reduced.json", "w"), indent=2, default=str)

# Cell 38
# Frozen secondary model -> test set, evaluated once. All five reduced models are reported for transparency only.
assert json.load(open(OUT_DIR / "selected_model_reduced.json"))["selected_model"] == red_name
red_final = {n: red_searches[n].best_estimator_ for n in MODELS}
rows = []
for n, e in red_final.items():
    sc_r, _, thr_r = get_scores(e, X_test); r = metrics_from_scores(y_test, sc_r, thr_r); r["model"] = n; rows.append(r)
red_test = pd.DataFrame(rows).set_index("model"); red_test.to_csv(TAB_DIR / "reduced_test_metrics_all_models.csv")

print(f"=== SECONDARY test result – {red_name} without num_users / num_sessions ===")
display(red_test.loc[[red_name], ["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "pr_auc", "TN", "FP", "FN", "TP"]].round(4))
print("All reduced-feature models on the same test set (reported only):")
display(red_test[["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc"]].round(4))

sc_r, _, thr_r = get_scores(red_final[red_name], X_test)
rows = []
for org in ["supervised", "remaining", "all"]:
    m = np.ones(len(y_test), bool) if org == "all" else (origin_test == org).values
    r = metrics_from_scores(y_test[m], sc_r[m], thr_r); r.update(dataset_origin=org, records=int(m.sum())); rows.append(r)
red_origin = pd.DataFrame(rows).set_index("dataset_origin"); red_origin.to_csv(TAB_DIR / "reduced_test_metrics_selected_by_origin.csv")
display(red_origin[["records", "f1", "recall", "specificity", "fpr", "roc_auc", "FP", "FN"]].round(4))

# Primary vs secondary on the test set
cmp = pd.DataFrame({"primary: " + selected_name + " (all 9 features)": test_tab.loc[selected_name],
                    "secondary: " + red_name + " (no num_users / num_sessions)": red_test.loc[red_name]}).T
display(cmp[["accuracy", "precision", "recall", "f1", "specificity", "fpr", "roc_auc", "FP", "FN"]].round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
cmr = confusion_matrix(y_test, (sc_r > thr_r).astype(int), labels=[0, 1])
sns.heatmap(cmr, annot=np.array([[f"TN\n{cmr[0,0]:,}", f"FP\n{cmr[0,1]:,}"], [f"FN\n{cmr[1,0]:,}", f"TP\n{cmr[1,1]:,}"]]), fmt="", cmap="Oranges",
            cbar=False, ax=axes[0], xticklabels=["Normal", "Outlier"], yticklabels=["Normal", "Outlier"])
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual"); axes[0].set_title(f"Secondary model on test set\n{red_name}, no num_users / num_sessions")
mp = ["precision", "recall", "f1", "specificity", "roc_auc"]; xx = np.arange(len(mp)); w = 0.38
axes[1].bar(xx - w/2, [test_tab.loc[selected_name, m] for m in mp], w, label="primary (9 features)", color="#2a9d8f", edgecolor="black", linewidth=0.5)
axes[1].bar(xx + w/2, [red_test.loc[red_name, m] for m in mp], w, label="secondary (no num_users / num_sessions)", color="#e9a23b", edgecolor="black", linewidth=0.5)
axes[1].set_xticks(xx); axes[1].set_xticklabels([METRIC_LABELS[m] for m in mp]); axes[1].set_ylim(0.8, 1.01); axes[1].legend(loc="lower left", fontsize=8)
axes[1].set_title("Test metrics: primary vs secondary model")
savefig("12_reduced_feature_secondary_model")

# Cell 40
est = final_models[selected_name]
_, score_method, default_thr = get_scores(est, X_test.head(2))
bundle = {
    "pipeline": est, "model_name": selected_name, "best_params": best_params[selected_name],
    "score_method": score_method, "decision_threshold": default_thr,
    "decision_rule": "predict Outlier (1) when score > decision_threshold",
    "feature_columns": list(P.ALL_FEATURES), "numeric_features": list(P.NUMERIC_FEATURES), "categorical_features": list(P.CATEGORICAL_FEATURES),
    "class_names": {0: "Normal", 1: "Outlier"}, "random_state": RANDOM_STATE,
    "cv": "PredefinedSplit, 5 group-aware folds (Person 1)", "cv_f1_mean": round(float(best_f1), 4),
    "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__, "joblib": joblib.__version__},
    "label_mapping": {"normal": 0, "outlier": 1, "attack": 1, "bot": "excluded (assumption, unconfirmed)"},
    "note": "Outlier is an anomaly label, not a confirmed cyberattack.",
}
joblib.dump(bundle, OUT_DIR / "best_model_bundle.joblib")
joblib.dump(est, OUT_DIR / "best_pipeline.joblib")
(OUT_DIR / "all_models").mkdir(exist_ok=True)
joblib.dump({"pipeline": red_final[red_name], "model_name": red_name, "removed_features": list(DROP_SHORTCUT), "best_params": red_params[red_name],
             "score_method": get_scores(red_final[red_name], X_test.head(2))[1], "decision_threshold": get_scores(red_final[red_name], X_test.head(2))[2],
             "role": "secondary robustness model, not the primary model"}, OUT_DIR / "secondary_reduced_feature_bundle.joblib")
for _n, _m in final_models.items():
    joblib.dump(_m, OUT_DIR / "all_models" / (_n.split()[0].lower() + "_pipeline.joblib"))

feat_out = list(est.named_steps["prep"].get_feature_names_out())
json.dump({"input_columns": P.ALL_FEATURES, "transformed_feature_names": feat_out, "model": selected_name,
           "score_method": score_method, "decision_threshold": default_thr, "positive_class": "Outlier (1)"},
          open(OUT_DIR / "feature_schema.json", "w"), indent=2)

# SHAP background: training data only
bg = X_train.sample(n=200, random_state=RANDOM_STATE); bg.to_csv(OUT_DIR / "shap_background_train_sample.csv", index=False)

# Demo rows for Person 3's integration test: 5 Normal + 5 Outlier test rows with the saved model's output
demo = pd.concat([X_test[y_test == 0].head(5), X_test[y_test == 1].head(5)])
demo_sc, _, _ = get_scores(est, demo)
demo = demo.assign(true_label=y_test.loc[demo.index].map({0: "Normal", 1: "Outlier"}), model_score=demo_sc.round(6),
                   model_prediction=np.where(demo_sc > default_thr, "Outlier", "Normal"))
demo.to_csv(OUT_DIR / "demo_examples_from_test.csv", index=False)

print("Saved:", sorted(p.name for p in OUT_DIR.iterdir() if p.is_file()))
print("Transformed feature names:", feat_out)

# Cell 41
# Reload from disk and check that the saved pipeline reproduces the in-memory predictions exactly
loaded = joblib.load(OUT_DIR / "best_model_bundle.joblib")
sc_loaded, _, _ = get_scores(loaded["pipeline"], X_test)
sc_mem, _, _ = get_scores(est, X_test)
assert np.allclose(sc_loaded, sc_mem), "reloaded pipeline differs!"
pred_loaded = (sc_loaded > loaded["decision_threshold"]).astype(int)
assert (pred_loaded == loaded["pipeline"].predict(X_test)).all(), "threshold rule differs from predict()"
print("Reload check OK |", loaded["model_name"], "| rule:", loaded["decision_rule"], "| threshold:", loaded["decision_threshold"])
print("Test F1 from reloaded pipeline:", round(f1_score(y_test, pred_loaded), 4))

# Single-record example, exactly as the Streamlit app will call it
one = pd.DataFrame([X_test.iloc[0].to_dict()])[loaded["feature_columns"]]
print("\nSingle record ->", {loaded["class_names"][int(loaded["pipeline"].predict(one)[0])]}, "| score:", round(float(get_scores(loaded["pipeline"], one)[0][0]), 4))
