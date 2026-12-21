# API Anomaly Detection — Group 03

Repository: https://github.com/Yosef924/API-Anomaly-Detection

Packaging notes: slides.pdf is a PDF reference; replace with the original slides.pptx before submission. Dataset source: https://www.kaggle.com/datasets/tangodelta/api-access-behaviour-anomaly-dataset. The two original CSVs are included in code/ along with prepared datasets and saved models for local reproduction. Dataset redistribution permission was not verified; confirm before submission. Saved models are included for convenience, not for committing to GitHub. Notebook code was exported to Python scripts with an explicit display import; execution has not been verified. Install requirements, then run from code/:

```sh
python 01_Data_Preparation.py
python 02_Model_Training_and_Evaluation.py
python -m streamlit run person3_deliverables/app.py
```

AI assistance: ChatGPT assisted with code/debugging and packaging, including notebook-to-script export. See AI declaration and confirm all member-specific usage.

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


# Person 2 deliverables – Model training and evaluation

Produced by `02_Model_Training_and_Evaluation.ipynb` (seed 42, scikit-learn 1.9.1). Needs Person 1's folder `person1_deliverables/` next to the notebook.

## Result and how to read it
Five classifiers were tuned with Person 1's grouped 5-fold CV (training data only). Mean validation F1: Decision Tree 1.000, Random Forest 1.000, linear SVM 0.989, Logistic Regression 0.987, KNN 0.981. The **Decision Tree (gini, max_depth=2, min_samples_leaf=1)** was selected before the test set was opened; it matches the Random Forest with a simpler, more interpretable structure, and both models are kept. Test set (6,844 records): TN 2,012, FP 0, FN 0, TP 4,832.

**This is a limitation, not a headline.** The tree is essentially `num_users <= 1 -> Outlier`, which holds in this dataset and may reflect how the data were collected or labelled. The 100 % shows the model fits this dataset; it does not show it detects real API attacks, and performance on new APIs, users and attack scenarios is unverified.

**Secondary robustness model (no `num_users`, no `num_sessions`, re-tuned, frozen, tested once):** Random Forest, CV F1 0.996, test F1 0.997 (FP 9, FN 17, ROC-AUC 0.9999). So `num_users` is not the only signal; the dataset is simply very separable. Not used to select the primary model.

**Limitations:** one train/test split and two source datasets; CV does not establish generalisation to unseen environments; no independent API dataset; an Outlier prediction is not confirmed malicious activity.

**Must be confirmed before submission:** the label mapping (attack -> Outlier, bot -> excluded). Only 22 Attack records exist.

## Project layout (keep it)
```
project/
  person1_deliverables/   <- preprocessing.py is required to load the models
  person2_deliverables/
  02_Model_Training_and_Evaluation.ipynb
  person3_handoff_report.html
```
Run Python from `project/`.

## Files
| File | Purpose |
|---|---|
| `best_model_bundle.joblib` | Dict: fitted pipeline, feature schema, class names, score method, threshold (0.5 on `predict_proba`, rule: Outlier if score > threshold), seed, library versions |
| `best_pipeline.joblib` | The fitted sklearn Pipeline alone (imputer + one-hot + classifier) |
| `secondary_reduced_feature_bundle.joblib` | Secondary Random Forest trained without `num_users` / `num_sessions` (robustness experiment only; needs the other seven inputs) |
| `all_models/*.joblib` | All five fitted pipelines (Random Forest is tied with the tree and can be used for the demo/SHAP instead) |
| `feature_schema.json` | Input columns, transformed feature names, decision rule |
| `shap_background_train_sample.csv` | 200 raw TRAINING rows for the SHAP background (no labels) |
| `demo_examples_from_test.csv` | 10 unseen test rows with the saved model's output, for integration testing |
| `selected_model.json` | The frozen selection, written before the test set was opened |
| `tables/` | CV summary, tuning results, test metrics, ablations, per-origin metrics, original-only baseline |
| `figures/` | 12 figures (CV comparison, train vs validation, learning curve, tuning curves, confusion matrices, ablation, threshold sweep, test ROC/PR, baseline, reduced-feature model) |

## For Person 3
```python
import sys, joblib, pandas as pd
sys.path.insert(0, "person1_deliverables")          # preprocessing.py must be importable
b = joblib.load("person2_deliverables/best_model_bundle.joblib")
X = pd.DataFrame([{...nine features...}])[b["feature_columns"]]
score = b["pipeline"].predict_proba(X)[:, 1][0]
label = "Outlier" if score > b["decision_threshold"] else "Normal"
```
* The score is a model score for the Outlier label, not the probability of a cyberattack. A depth-2 tree gives only a few distinct scores.
* For SHAP use the tree/forest explainer on `pipeline.named_steps["prep"].transform(...)`; feature names are in `feature_schema.json`.
* `ip_type` may be `default`, `datacenter`, `private_ip` or `google_bot`; unseen categories become all zeros.

## Open decisions
Label mapping (unconfirmed, see above); whether note 8 needs the original-only baseline (notebook Section 9); whether the demo uses the Decision Tree or the tied Random Forest.


# PERSON 3 — Explainability & Prediction Interface

## 1. Project Responsibility

Person 3 is responsible for explaining the overall machine learning model behaviour and individual predictions, developing the prediction interface, and integrating the final system.

## 2. Tasks

### 2.1 Model Explainability
- Use SHAP (SHapley Additive exPlanations) to explain overall model behaviour and individual predictions.
- Use feature importance to identify the most influential behavioural features.
- Analyze how individual features contribute to Normal and Outlier predictions.
- Explain the model's decision-making process using visualizations.

### 2.2 Prediction Interface
- Build an interactive Streamlit application.
- Load the saved machine learning model and preprocessing pipeline.
- Allow users to enter API behavioural features manually.
- Support CSV file upload and prediction for selected records.
- Validate user inputs and required CSV columns.
- Display the predicted class: Normal or Outlier.
- Display the estimated model score for the Outlier class.
- Display the most influential features using SHAP explanations.

### 2.3 Testing & Integration
- Test the prediction interface using unseen examples.
- Verify predictions for both Normal and Outlier records.
- Test manual input and CSV upload functionality.
- Verify that individual SHAP explanations correspond to the selected input.
- Integrate the interface with the saved model and preprocessing pipeline.
- Prepare the final working application.

## 3. Required Graphs

1. **Global Feature Importance:** Explains the overall importance of model features.
2. **SHAP Summary Plot:** Shows the impact and distribution of feature contributions.
3. **Individual SHAP Waterfall Plot:** Explains how individual features contribute to a single prediction.

## 4. Libraries & Technologies

- SHAP
- Streamlit
- Pandas
- Matplotlib
- Joblib
- NumPy
- Scikit-learn

## 5. Deliverables

| Deliverable | Description |
|---|---|
| `app.py` | Interactive Streamlit prediction application |
| `requirements.txt` | Required Python libraries |
| `README.md` | Person 3 documentation |
| Global Feature Importance | Overall model feature importance graph |
| SHAP Summary Plot | Global SHAP explanation |
| Individual SHAP Waterfall Plots | Individual prediction explanations |
| CSV Testing Evidence | Screenshots of prediction tests |
| Final Integrated Interface | Working application connected to the saved model |

## 6. Testing Results

The CSV upload interface was tested using `demo_examples_from_test.csv`.

Confirmed test cases:

| CSV Row | Prediction | Outlier Score | Status |
|---:|---|---:|---|
| 1 | Normal | 0.00 | Passed |
| 2 | Normal | 0.00 | Passed |
| 3 | Normal | 0.00 | Passed |
| 6 | Outlier | 1.00 | Passed |
| 8 | Outlier | 1.00 | Passed |
| 9 | Outlier | 1.00 | Passed |
| 10 | Outlier | 1.00 | Passed |

Rows 4, 5, and 7 are pending verification.

## 7. Important Model Considerations

- The selected Decision Tree is strongly influenced by `num_users` in the inspected predictions.
- The SHAP explanations show how the model reaches its predictions.
- An Outlier prediction represents an anomaly label, not a confirmed cyberattack.
- Strong results on the supplied test dataset do not guarantee performance on new APIs, users, or attack scenarios.
- The model's limitations must be considered when presenting the results.

## 8. Final Objective

Deliver a working Streamlit application that allows users to input API behavioural data, receive Normal or Outlier predictions, view the estimated model score, and understand individual predictions through SHAP explainability.