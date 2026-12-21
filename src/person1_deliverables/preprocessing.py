"""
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
