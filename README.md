# Task 3 — Advanced ML Model Development & Evaluation

Predicting term-deposit subscription from bank telemarketing data (UCI Bank Marketing, 41,188 records, 20 features). Binary classification.

**Best model:** LightGBM tuned with Bayesian optimisation (Optuna) — test **PR-AUC 0.473**, **ROC-AUC 0.799**, 4.6× lift in the top 10% (baseline logistic regression: 0.442 / 0.786).

## Project structure
```
Advanced-Machine-Learning-Model-Development-Evaluation/
├── README.md
├── requirements.txt
├── build_report.py              # regenerates report/Task3_Report.pdf from outputs/
├── data/raw/bank-additional-full.csv
├── docs/DATASET.md              # dataset name, source, URL, reason for selection
├── notebooks/
│   └── Task3_Bank_Marketing_ML.ipynb   # full workflow, executed with outputs
├── src/
│   ├── config.py                # paths, seed, column groups, plot style
│   ├── data_loader.py           # loads official UCI or CSV copy, normalises columns
│   ├── preprocessing.py         # quality report, cleaning, outlier capping, split, encoders
│   ├── features.py              # 10 engineered features (fitted on train only)
│   ├── models.py                # baselines, advanced models, Optuna tuning
│   ├── evaluate.py              # metrics, threshold selection, evaluation plots
│   └── explain.py               # SHAP, permutation importance, error analysis
├── outputs/
│   ├── figures/                 # 16 figures (EDA, evaluation, explainability)
│   ├── models/lightgbm_tuned_pipeline.joblib
│   └── metrics.json
└── report/Task3_Report.pdf
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Task3_Bank_Marketing_ML.ipynb   # Run All (~6 min, tuning is the slow part)
python build_report.py                                      # optional: rebuild the PDF
```
**Google Colab:** upload the whole folder (or zip and unzip it), then in the first cell run
`%pip install -q xgboost lightgbm shap optuna` and `%cd /content/Advanced-Machine-Learning-Model-Development-Evaluation`.

## Workflow
1. Data quality assessment (hidden missing values, sentinel, duplicates, leakage, imbalance)
2. Cleaning + preprocessing pipeline (imputation, outlier capping, one-hot encoding, scaling)
3. Stratified 70/15/15 train/validation/test split
4. 10 engineered features + ablation study of their impact
5. Baselines: Logistic Regression, Decision Tree
6. Advanced: Random Forest, XGBoost, LightGBM
7. Bayesian hyperparameter tuning of LightGBM (Optuna TPE, 50 trials, 5-fold CV PR-AUC)
8. Test evaluation: ROC, PR, confusion matrix, threshold trade-off, calibration, cumulative gains
9. Explainability: SHAP + permutation importance
10. Error analysis, limitations, deployment risks, improvements

Random seed 42 everywhere → results are reproducible.
