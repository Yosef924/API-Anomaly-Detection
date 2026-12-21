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
st.set_page_config(page_title="API Anomaly Detection")


@st.cache_resource
def load():
    bundle = joblib.load(P2 / "best_model_bundle.joblib")
    prep = bundle["pipeline"].named_steps["prep"]
    background = pd.read_csv(P2 / "shap_background_train_sample.csv")
    background = background[bundle["feature_columns"]]
    explainer = shap.TreeExplainer(
        bundle["pipeline"].named_steps["clf"],
        prep.transform(background),
    )
    examples = pd.read_csv(P2 / "demo_examples_from_test.csv")
    return bundle, prep, explainer, examples


b, prep, explainer, demo = load()
cols = b["feature_columns"]

CHOICES = {
    "ip_type": ["default", "datacenter", "private_ip", "google_bot"],
    "source": ["E", "F"],
}

LABELS = {
    "inter_api_access_duration(sec)": "Average time between API calls (sec)",
    "api_access_uniqueness": "API access uniqueness (0 to 1)",
    "sequence_length(count)": "Sequence length (calls)",
    "vsession_duration(min)": "Session duration",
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
        "to the Decision Tree's splitting decisions."
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(results.index, results.values, color="#2a9d8f")
    ax.set_xlabel("Feature importance")
    ax.set_title("Overall Model Feature Importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_shap_summary():
    """Show SHAP impact across the held-out demonstration examples."""
    st.subheader("SHAP Summary Plot")
    st.write(
        "Each dot represents one held-out test example. Values to the right "
        "push the model toward Outlier; values to the left push it toward Normal. "
        "For categorical features, colors represent the category codes shown "
        "in the input choices."
    )

    X = demo[cols].copy()
    transformed = prep.transform(X)
    shap_values = get_outlier_shap_values(transformed)
    grouped_values = group_shap_by_original_feature(shap_values)
    display_values = make_summary_display_values(X)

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


def problems(row):
    out = []
    for col in cols:
        value = row[col]
        if col in CHOICES:
            if value not in CHOICES[col]:
                out.append(
                    f"{LABELS[col]} must be one of: {', '.join(CHOICES[col])}"
                )
            continue

        value = pd.to_numeric(value, errors="coerce")
        if not np.isfinite(value) or value < 0:
            out.append(f"{LABELS[col]} must be a number, 0 or more")
        elif col == "num_users" and value < 1:
            out.append("Number of users must be at least 1")
        elif col == "api_access_uniqueness" and value > 1:
            out.append("API access uniqueness cannot exceed 1")

    return out


def show(row):
    errors = problems(row)
    if errors:
        for error in errors:
            st.error(error)
        return

    X = pd.DataFrame([row])[cols]
    for col in cols:
        if col not in CHOICES:
            X[col] = X[col].astype(float)

    score = b["pipeline"].predict_proba(X)[0, 1]
    if score > b["decision_threshold"]:
        st.error("Prediction: **Outlier**")
    else:
        st.success("Prediction: **Normal**")

    st.metric("Model score for Outlier (0 to 1)", f"{score:.2f}")

    transformed = prep.transform(X)
    shap_values = get_outlier_shap_values(transformed)
    grouped_values = group_shap_by_original_feature(shap_values)
    st.subheader("Individual SHAP Waterfall Plot")
    st.caption(
        "This plot explains this single prediction. Red features push toward "
        "Outlier; blue features push toward Normal."
    )

    feature_display_names = []
    for col in cols:
        value = X.iloc[0][col]
        if col in CHOICES:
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
st.caption("An Outlier label is not a confirmed cyberattack.")

show_global_feature_importance()
show_shap_summary()

manual, upload = st.tabs(["Enter values", "Upload CSV"])

with manual:
    i = st.selectbox(
        "Start from a test example",
        range(len(demo)),
        format_func=lambda index: (
            f"Example {index + 1} (true label: {demo.true_label[index]})"
        ),
    )
    row = {}
    left, right = st.columns(2)

    for index, col in enumerate(cols):
        box = left if index % 2 == 0 else right
        if col in CHOICES:
            default_index = (
                CHOICES[col].index(demo.iloc[i][col])
                if demo.iloc[i][col] in CHOICES[col]
                else 0
            )
            row[col] = box.selectbox(
                LABELS[col],
                CHOICES[col],
                index=default_index,
                key=f"{col}{i}",
            )
        else:
            row[col] = box.number_input(
                LABELS[col],
                min_value=0.0,
                value=float(demo.iloc[i][col]),
                format="%.6f",
                key=f"{col}{i}",
            )

    if st.button("Predict", type="primary"):
        show(row)

with upload:
    uploaded_file = st.file_uploader(
        "CSV containing the nine feature columns",
        type="csv",
    )
    if uploaded_file:
        try:
            data = pd.read_csv(uploaded_file)
        except Exception:
            data = pd.DataFrame()

        missing = [col for col in cols if col not in data.columns]
        if data.empty or missing:
            st.error(
                "Could not use this file. Missing columns or rows: "
                + ", ".join(missing)
            )
        else:
            row_number = st.number_input(
                "Row to check",
                min_value=1,
                max_value=len(data),
                value=1,
                step=1,
            )
            show(data.iloc[int(row_number) - 1][cols].to_dict())

with st.expander("About this model and its limitations"):
    st.markdown(
        "- The selected Decision Tree is strongly driven by the number of users.\n"
        "- Strong results on this dataset's test records do not prove performance "
        "on new APIs, users, or attacks.\n"
        "- Evaluation uses one train/test split and does not include an "
        "independent external dataset.\n"
        "- The label mapping (attack = Outlier, bot excluded) is not yet confirmed."
    )
