import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

P1 = ROOT / "person1_deliverables"
P2 = ROOT / "person2_deliverables"

sys.path.insert(0, str(P1))
st.set_page_config(page_title="API Anomaly Detection", layout="wide")



MODEL_OPTIONS = {
    "Decision Tree (9 features)": "best_model_bundle.joblib",
    "Random Forest (7 features)": "secondary_reduced_feature_bundle.joblib",
}

selected_model = st.sidebar.selectbox(
    "Select model",
    list(MODEL_OPTIONS.keys())
)


@st.cache_resource
def load(bundle_filename):
    bundle = joblib.load(P2 / bundle_filename)

    if "feature_columns" not in bundle:
        original_bundle = joblib.load(P2 / "best_model_bundle.joblib")

        bundle["feature_columns"] = [
            col for col in original_bundle["feature_columns"]
            if col not in bundle["removed_features"]
        ]

    prep = bundle["pipeline"].named_steps["prep"]


    background = pd.read_csv(P2 / "shap_background_train_sample.csv")
    background = background[bundle["feature_columns"]]

    explainer = shap.TreeExplainer(
        bundle["pipeline"].named_steps["clf"],
        prep.transform(background),
    )

    # Preserve the original ten examples and add 45 per class from held-out data.
    original = pd.read_csv(P2 / "demo_examples_from_test.csv")
    features = [c for c in original.columns if c not in
                ("true_label", "model_score", "model_prediction")]
    test = pd.read_csv(P1 / "test.csv")
    candidates = test.dropna(subset=features).copy()
    numeric = [c for c in features if c not in ("ip_type", "source")]
    candidates = candidates.loc[np.isfinite(candidates[numeric]).all(axis=1)
                                & (candidates[numeric] >= 0).all(axis=1)
                                & (candidates["num_users"] >= 1)
                                & (candidates["api_access_uniqueness"] <= 1)
                                & candidates["ip_type"].isin(["default", "datacenter", "private_ip", "google_bot"])
                                & candidates["source"].isin(["E", "F"])]
    candidates["true_label"] = candidates["classification"].map({0: "Normal", 1: "Outlier"})
    keys = features + ["true_label"]
    candidates = candidates[keys].drop_duplicates()
    candidates = candidates.merge(original[keys].drop_duplicates(), on=keys,
                                  how="left", indicator=True)
    candidates = candidates.loc[candidates["_merge"] == "left_only", keys]
    extra = []
    for label in ("Normal", "Outlier"):
        pool = candidates.loc[candidates["true_label"] == label]
        needed = max(0, 50 - int((original["true_label"] == label).sum()))
        extra.append(pool.sample(n=min(needed, len(pool)), random_state=42))
    examples = pd.concat([original[keys], *extra], ignore_index=True)
    return bundle, prep, explainer, examples


b, prep, explainer, demo = load(MODEL_OPTIONS[selected_model])
cols = b["feature_columns"]


CHOICES = {
    "ip_type": ["default", "datacenter", "private_ip", "google_bot"],
    "source": ["E", "F"],
}

LABELS = {
    "inter_api_access_duration(sec)": "Average time between API calls (sec)",
    "api_access_uniqueness": "API access uniqueness (0 to 1)",
    "sequence_length(count)": "Sequence length (calls)",
    "vsession_duration(min)": "Session duration (min)",
    "ip_type": "IP type",
    "num_sessions": "Number of sessions",
    "num_users": "Number of users",
    "num_unique_apis": "Number of unique APIs",
    "source": "Data source",
}


def get_outlier_shap_values(X_transformed):
    """Return SHAP values for class 1 (Outlier)."""
    values = explainer.shap_values(X_transformed)

    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    elif hasattr(values, "values"):
        values = values.values

    values = np.asarray(values)

    # SHAP versions may return (rows, features, classes).
    if values.ndim == 3:
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}; "
            "expected rows x transformed features."
        )

    return values


def group_shap_by_original_feature(shap_values):
    """Combine one-hot encoded SHAP values into their original features."""
    transformed_names = prep.get_feature_names_out()
    grouped = np.zeros((shap_values.shape[0], len(cols)), dtype=float)

    for transformed_index, transformed_name in enumerate(transformed_names):
        clean_name = transformed_name.split("__")[-1]

        original_index = next(
            (
                index
                for index, col in enumerate(cols)
                if clean_name == col
                or (
                    col in CHOICES
                    and clean_name.startswith(col + "_")
                )
            ),
            None,
        )

        if original_index is not None:
            grouped[:, original_index] += shap_values[:, transformed_index]

    return grouped


def make_summary_display_values(X):
    """Create numeric display values for the SHAP beeswarm color scale."""
    display = pd.DataFrame(index=X.index)

    for col in cols:
        if col in CHOICES:
            mapping = {value: index for index, value in enumerate(CHOICES[col])}
            display[LABELS[col]] = X[col].map(mapping).astype(float)
        else:
            display[LABELS[col]] = pd.to_numeric(X[col], errors="coerce")

    return display.to_numpy(dtype=float)


def show_global_feature_importance():
    """Display overall Decision Tree split importance."""
    clf = b["pipeline"].named_steps["clf"]
    transformed_names = prep.get_feature_names_out()
    importances = clf.feature_importances_
    totals = {col: 0.0 for col in cols}

    for name, importance in zip(transformed_names, importances):
        clean_name = name.split("__")[-1]
        original_feature = next(
            (
                col for col in cols
                if clean_name == col
                or (
                    col in CHOICES
                    and clean_name.startswith(col + "_")
                )
            ),
            None,
        )
        if original_feature is not None:
            totals[original_feature] += importance

    results = pd.Series(
        {LABELS[col]: value for col, value in totals.items()}
    ).sort_values()

    st.subheader("Global Feature Importance")
    st.write(
        "This graph shows each original feature's contribution "
        f"to the {selected_model} splitting decisions (impurity reduction)."
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(results.index, results.values, color="#2a9d8f")
    ax.set_xlabel("Feature importance")
    ax.set_title("Overall Model Feature Importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner="Computing SHAP for held-out records...")
def summary_data(bundle_filename):
    from sklearn.model_selection import train_test_split
    test = pd.read_csv(P1 / "test.csv")
    if len(test) > 500:
        test, _ = train_test_split(test, train_size=500, stratify=test["classification"], random_state=42)
    X = test[cols].copy()
    grouped = group_shap_by_original_feature(get_outlier_shap_values(prep.transform(X)))
    scores = b["pipeline"].predict_proba(X)[:, 1]
    if not np.allclose(get_outlier_base_value() + grouped.sum(axis=1), scores, atol=1e-4):
        raise ValueError("SHAP contributions do not reconstruct model scores.")
    return X, grouped


def show_shap_summary():
    """Show SHAP impact across the held-out demonstration examples."""
    st.subheader("SHAP Summary Plot")
    st.write(
        "Each dot represents one held-out test example. Values to the right "
        "push the model toward Outlier; values to the left push it toward Normal. "
        "For categorical features, colors represent the category codes shown "
        "in the input choices."
    )

    X, grouped_values = summary_data(MODEL_OPTIONS[selected_model])
    display_values = make_summary_display_values(X)
    st.caption(f"Fixed stratified sample: {len(X)} held-out records.")
    importance = pd.Series(np.abs(grouped_values).mean(axis=0), index=[LABELS[c] for c in cols]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(importance.index, importance.values, color="#2a9d8f")
    ax.set_xlabel("Mean absolute grouped SHAP value")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    shap.summary_plot(
        grouped_values,
        features=display_values,
        feature_names=[LABELS[col] for col in cols],
        plot_type="dot",
        show=False,
        max_display=len(cols),
    )
    fig = plt.gcf()
    fig.set_size_inches(9, 5.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
def get_outlier_base_value():
    """Get the SHAP baseline for class 1 (Outlier)."""
    value = explainer.expected_value

    if isinstance(value, (list, tuple)):
        value = value[1] if len(value) > 1 else value[0]

    value = np.asarray(value)
    if value.ndim == 0:
        return float(value)

    flat = value.reshape(-1)
    return float(flat[1] if flat.size > 1 else flat[0])


def problems(row, allow_missing=False):
    out = []
    for col in cols:
        value = row[col]
        if allow_missing and pd.isna(value):
            continue
        if col in CHOICES:
            if pd.isna(value) or value not in CHOICES[col]:
                out.append(
                    f"{LABELS[col]} must be one of: {', '.join(CHOICES[col])}"
                )
            continue

        value = pd.to_numeric(value, errors="coerce")
        if pd.isna(value) or not np.isfinite(value) or value < 0:
            out.append(f"{LABELS[col]} must be a number, 0 or more")
        elif col == "num_users" and value < 1:
            out.append("Number of users must be at least 1")
        elif col == "api_access_uniqueness" and value > 1:
            out.append("API access uniqueness cannot exceed 1")

    return out


def show(row, allow_missing=False):
    errors = problems(row, allow_missing=allow_missing)
    if errors:
        for error in errors:
            st.error(error)
        return

    X = pd.DataFrame([row])[cols]
    for col in cols:
        if col not in CHOICES:
            X[col] = X[col].astype(float)

    if X.isna().any(axis=None):
        st.info("Missing feature values are filled by the saved training-fitted preprocessing pipeline.")
    score = b["pipeline"].predict_proba(X)[0, 1]
    if score > b["decision_threshold"]:
        st.error("Prediction: **Outlier**")
    else:
        st.success("Prediction: **Normal**")

    st.metric("Model score for Outlier (0 to 1)", f"{score:.4f}")
    st.caption(f"Outlier when score > {b['decision_threshold']:g}; otherwise Normal. This is not a cyberattack probability.")

    transformed = prep.transform(X)
    shap_values = get_outlier_shap_values(transformed)
    grouped_values = group_shap_by_original_feature(shap_values)
    if not np.isclose(get_outlier_base_value() + grouped_values[0].sum(), score, atol=1e-4):
        st.error("SHAP reconstruction check failed; explanation withheld.")
        return
    st.subheader("Individual SHAP Waterfall Plot")
    st.caption(
        "This plot explains this single prediction. Red features push toward "
        "Outlier; blue features push toward Normal."
    )

    feature_display_names = []
    for col in cols:
        value = X.iloc[0][col]
        if pd.isna(value):
            feature_display_names.append(f"{LABELS[col]} (missing; imputed)")
        elif col in CHOICES:
            feature_display_names.append(f"{LABELS[col]} ({value})")
        else:
            feature_display_names.append(
                f"{LABELS[col]} = {float(value):g}"
            )

    explanation = shap.Explanation(
        values=grouped_values[0],
        base_values=get_outlier_base_value(),
        data=None,
        feature_names=feature_display_names,
    )

    shap.plots.waterfall(
        explanation,
        max_display=len(cols),
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(10, 6)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.title("API Anomaly Detection")
st.caption("Offline behavioural classification • An Outlier is not a confirmed cyberattack.")
st.subheader(selected_model)

@st.cache_data
def metrics():
    a = pd.read_csv(P2 / "tables" / "test_metrics_all_models.csv")
    r = pd.read_csv(P2 / "tables" / "reduced_test_metrics_all_models.csv")
    return pd.DataFrame([a.loc[a.model == "Decision Tree"].iloc[0], r.loc[r.model == "Random Forest"].iloc[0]], index=list(MODEL_OPTIONS))

results = metrics()
current = results.loc[selected_model]
for box, key, label in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"], ["Accuracy", "Precision", "Recall", "F1-score"]):
    box.metric(label, f"{current[key]:.2%}")
st.caption("Saved held-out test results; precision, recall and F1 refer to Outlier.")
page = st.sidebar.radio("Section", ["Prediction", "Explainability", "Model comparison"])
if page == "Explainability":
    show_global_feature_importance()
    show_shap_summary()
elif page == "Model comparison":
    st.subheader("Held-out test comparison")
    st.dataframe(results[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].style.format("{:.2%}"))
    for name, record in results.iterrows():
        st.markdown(f"**{name}**")
        st.table(pd.DataFrame([[int(record.TN), int(record.FP)], [int(record.FN), int(record.TP)]], index=["Actual Normal", "Actual Outlier"], columns=["Predicted Normal", "Predicted Outlier"]))
    st.info("The reduced model excludes num_users and num_sessions. Both models were evaluated on the same held-out dataset; this is not independent external validation.")
else:
    manual, upload = st.tabs(["Enter values", "Upload CSV"])
    with manual:
        i = st.selectbox("Start from a test example", range(len(demo)), format_func=lambda index: f"Example {index+1} (original label: {demo.true_label.iloc[index]})")
        prefix = f"{selected_model}:{i}:"
        def reset_example():
            for col in cols:
                original = demo.iloc[i][col]
                st.session_state[prefix + col] = (
                    original if col in CHOICES else float(original)
                )

        st.button("Reset example", on_click=reset_example)
        row = {}
        left, right = st.columns(2)
        for index, col in enumerate(cols):
            box = left if index % 2 == 0 else right
            original = demo.iloc[i][col]
            if col in CHOICES:
                row[col] = box.selectbox(LABELS[col], CHOICES[col], index=CHOICES[col].index(original), key=prefix+col)
            else:
                row[col] = box.number_input(LABELS[col], min_value=0.0, value=float(original), format="%.10f", key=prefix+col)
        modified = any(row[c] != demo.iloc[i][c] if c in CHOICES else not np.isclose(row[c], float(demo.iloc[i][c]), rtol=0, atol=1e-12) for c in cols)
        if modified:
            st.info("Modified example: ground truth is unknown. The original label no longer applies to these inputs.")
        else:
            st.caption(f"Original dataset label: {demo.true_label.iloc[i]}")
        if st.button("Predict", type="primary"):
            show(row)
    with upload:
        st.caption("Required columns: " + ", ".join(cols))
        st.download_button("Download CSV template", demo[cols].head(1).to_csv(index=False), "api_template.csv", "text/csv")
        uploaded = st.file_uploader(f"CSV with {len(cols)} required feature columns", type="csv", key=selected_model)
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
                missing = [c for c in cols if c not in data.columns]
                if missing or data.empty:
                    st.error("Empty CSV or missing columns: " + ", ".join(missing))
                else:
                    X = data[cols].copy()
                    errors = ["; ".join(problems(row, allow_missing=True)) for row in X.to_dict("records")]
                    valid = np.array([not e for e in errors])
                    output = data.copy()
                    output["app_validation_error"] = errors
                    output["app_outlier_score"] = np.nan
                    output["app_prediction"] = "Invalid input"
                    if valid.any():
                        clean = X.loc[valid].copy()
                        for c in cols:
                            if c not in CHOICES:
                                clean[c] = clean[c].astype(float)
                        scores = b["pipeline"].predict_proba(clean)[:, 1]
                        output.loc[valid, "app_outlier_score"] = scores
                        output.loc[valid, "app_prediction"] = np.where(scores > b["decision_threshold"], "Outlier", "Normal")
                    st.write(output["app_prediction"].value_counts().to_dict())
                    st.dataframe(output.head(1000))
                    st.download_button("Download all predictions", output.to_csv(index=False), "api_predictions.csv", "text/csv")
                    if valid.any():
                        n = st.selectbox("Explain CSV row (1-based)", np.flatnonzero(valid)+1)
                        if st.button("Explain selected row"):
                            show(X.iloc[int(n)-1].to_dict(), allow_missing=True)
            except Exception as exc:
                st.error(f"CSV processing failed: {exc}")

with st.expander("About this model and its limitations"):
    if selected_model.startswith("Decision Tree"):
        st.write("The original model relies heavily on number of users, a suspected dataset shortcut.")
    else:
        st.write("The reduced model removes number of users and sessions. Data source remains influential; its meaning and possible shortcut effects require investigation.")
    st.markdown("- High test scores do not establish generalization to new APIs or confirmed attacks.\n- No independent external validation.\n- Label mapping (attack = Outlier, bot excluded) remains provisional.\n- Manual edits may create unrealistic combinations; scores are not calibrated attack risks.\n- Categorical SHAP colors are arbitrary codes, not ordinal measurements.")
