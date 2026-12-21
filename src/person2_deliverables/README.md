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
