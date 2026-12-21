# Person 2 — Model Training and Evaluation

This repository contains **only Person 2's model-training/evaluation deliverables**:
five-classifier comparison, tuning, grouped cross-validation, over/under-fitting
checks, robustness/ablation experiments, threshold analysis, and test evaluation.

## Scope and dependencies

This work depends on Person 1's `person1_deliverables/` folder, especially
`preprocessing.py`, `train.csv`, `test.csv`, and the precomputed group-aware CV
fold assignments. Those files are intentionally not included because this
repository is limited to Person 2's contribution. Obtain them from the team
handoff using the approved data-sharing method, and place `person1_deliverables/`
next to the notebook before running it.

Person 2 does not include Person 3's Streamlit application or SHAP integration.

## Contents

- `notebooks/02_Model_Training_and_Evaluation.ipynb`: complete Person 2 workflow.
- `src/`: Person 2's feature schema, model-selection metadata, SHAP background
  sample and demo examples.
- `results/tables/`: CV, tuning, test, ablation and per-origin metrics.
- `results/figures/`: evaluation figures.
- `config/experiment.json`: documented seed and model-selection settings.

## Environment

Use Python 3.12. The notebook reports exact runtime versions of Python, pandas,
NumPy and scikit-learn when executed. `requirements.txt` pins scikit-learn to
the version recorded in the Person 2 README (1.9.1); the remaining dependency
versions must be captured from the original working environment before claiming
a fully locked/reproducible environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

1. Obtain the approved `person1_deliverables/` folder from the team.
2. Put it beside this repository's `notebooks/` folder (or adapt the notebook's
   paths consistently).
3. Open and run all cells in `notebooks/02_Model_Training_and_Evaluation.ipynb`
   from the project root, in order.

The notebook uses random seed **42**, Person 1's precomputed group-aware
5-fold split, and an 80/20 group-aware train/test split already created by
Person 1. It writes generated tables, figures and model artifacts to
`person2_deliverables/` when run from the original handoff layout.

## Main findings and limitations

The selected primary model is a depth-2 Decision Tree (gini, `max_depth=2`,
`min_samples_leaf=1`). The supplied handoff reports 100% test metrics, but the
tree effectively learns `num_users <= 1 -> Outlier`. This may reflect the
dataset's label construction or collection process; it is not evidence of
real-world API attack detection.

The secondary feature-ablation experiment removes `num_users` and
`num_sessions`; its selected Random Forest reports CV F1 0.996 and test F1
0.997 in the supplied results. It is a secondary robustness experiment, not
the primary selected model.

Label mapping (Attack -> Outlier, Bot -> excluded) requires instructor/team
confirmation. Only 22 Attack-labelled records were present in the handoff.
An Outlier prediction is not confirmation of malicious activity.

## Reproducibility and remaining requirements

- This repository cannot reproduce the split or preprocessing from raw data
  alone; Person 1's approved data and preprocessing module are required.
- Full exact dependency locking remains to be completed from the original
  environment. Do not claim the requirements file is a complete lockfile.
- The training workflow is a notebook, not yet refactored into separate
  modular loading, preprocessing, training and evaluation scripts.
- Trained `.joblib` models are excluded in accordance with the assignment rule.
  Regenerate them by running the notebook with the required Person 1 data.
- Run `ruff check .` after installing Ruff and resolve reported issues before
  submission.
