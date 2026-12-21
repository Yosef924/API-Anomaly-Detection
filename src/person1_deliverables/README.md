# Person 1 deliverables – Data preparation and feature analysis

Project: Machine Learning-Based API Anomaly Detection (supervised binary classification, Normal = 0, Outlier = 1).
Everything here was produced by `01_Data_Preparation.ipynb` (random seed 42).

## 1. Files

| File | What it is |
|---|---|
| `01_Data_Preparation.ipynb` | Full code, explanations, dataset comparison, EDA and conclusions |
| `merged_dataset.csv` | 34,207 records x 10 columns (9 features + `classification`). Structural cleaning done; NOT imputed/scaled/encoded |
| `train.csv` / `test.csv` | 27,363 / 6,844 records (79.99% / 20.01%); same 10 columns; untransformed |
| `split_metadata.csv` | Audit table aligned with the CSVs (see section 6). **Never a model input** |
| `removed_records.csv` | The 1,309 excluded Bot records and the 606 removed duplicate copies, with reasons |
| `preprocessing.py` | Unfitted scaled / unscaled preprocessors and a `load_split()` helper |
| `figures/` | 12 EDA figures (01-12) |

## 2. Label mapping (ASSUMPTIONS - not yet confirmed by the doctor)

| Original label | Dataset | Binary target | Records kept |
|---|---|---|---|
| normal | both | 0 | 10,052 |
| outlier | both | 1 | 24,133 |
| attack | remaining only | 1 | 22 |
| bot | remaining only | excluded | 0 (1,309 excluded) |

The mapping lives in `LABEL_MAPPING` at the top of the notebook; change it and re-run to try another policy.

## 3. Removed and retained records

* Raw rows: 1,699 (supervised) + 34,423 (remaining) = 36,122.
* Excluded Bot records: 1,309  ->  34,813 merged rows (the figure expected in the plan).
* Removed exact duplicate records: 606 (same `_id`, same nine features, same label; first copy kept)  ->  **34,207 final records**.
* Retained but grouped: records that share identical behavioural features with a different `_id`, or that appear in both original files. No label conflicts were found.
* Record groups: 33,933 groups; 219 groups contain more than one record (largest = 7).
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
* Class imbalance (about 71% Outlier): try `class_weight="balanced"` where supported; if you resample, do it inside training folds only.
* Run a with/without `source` comparison (see findings below). `dataset_origin` in `split_metadata.csv` also allows an original-dataset baseline if the doctor asks for one.
* If you save a fitted pipeline with joblib, keep `preprocessing.py` importable when loading it.

## 6. `split_metadata.csv` columns

`row_id` (stable id, S = supervised, R = remaining) | `merged_position` (row number in `merged_dataset.csv`) | `dataset_origin` | `original_id` | `original_row_index` | `original_label` | `classification` | `group_id` | `group_size` | `split` (train/test) | `suggested_cv_fold` (0-4, train only) | `stratum`.
Rows with `split == "train"` appear in `train.csv` in the same order (likewise for test). Do not confuse the feature `source` (E/F) with `dataset_origin`.

## 7. Key findings (verified in the executed notebook)


* Final data: **34,207 records** (10,052 Normal = 29.39 %, 24,155 Outlier = 70.61 %); train 27,363 / test 6,844; 33,933 record groups; no group, ID or feature-combination overlap between train and test.
* The project plan's "0 exact duplicates" holds only because of the unique row-index column; 606 exact duplicate records were found and removed.
* Bot records are mostly ordinary crawlers (1,204 of 1,309), which supports excluding them. Only 22 Attack records exist.
* **`num_users` almost determines the label in the training data** (all Normal records have >= 2 users; 19,322 of 19,323 Outliers have exactly 1). Expect near-perfect model scores and run ablations without `num_users` / `num_sessions` and without `source`.
* `source` and `ip_type` relate to the label with very different strength in the two files; Normal records of the two files occupy different regions of the feature space. Evaluate per dataset origin.
* `num_sessions` and `num_users` are strongly correlated (Pearson 0.93).
* Class imbalance is moderate (2.40 : 1).


## 8. Limitations and unresolved decisions

* Bot -> excluded and Attack -> Outlier are assumptions awaiting the doctor's confirmation. Only 22 Attack records exist.
* Whether an extra original-dataset baseline is required is still open (Person 2 to clarify); the metadata supports it.
* The meaning/units of some features (for example `vsession_duration(min)`) are not documented in the CSV files.
* An Outlier label is not a confirmed cyberattack. EDA shows association, not causation or model importance.
