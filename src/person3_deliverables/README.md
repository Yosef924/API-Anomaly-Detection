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