# Credit Card / Bank Payment Fraud Detection

A SMOTE-enhanced ensemble learning framework for detecting fraudulent bank
transactions in a highly imbalanced dataset (~1.2% fraud rate).

## Problem

Fraudulent transactions are vastly outnumbered by legitimate ones, which
biases standard machine learning models toward the majority class and
causes them to miss most real fraud. This project addresses that with
synthetic oversampling (SMOTE) and gradient-boosting ensemble models,
evaluated with metrics suited to imbalanced classification (precision,
recall, F1, ROC-AUC) rather than plain accuracy.

## Approach

1. **Preprocessing** — clean raw fields, fix missing/invalid values,
   label-encode categorical features (customer, merchant, category, etc.)
2. **Class balancing** — apply SMOTE to the training set only, generating
   synthetic minority-class (fraud) examples rather than duplicating
   existing ones
3. **Model training** — Logistic Regression, KNN, Decision Tree, Random
   Forest, and three gradient boosting models: CatBoost, XGBoost, LightGBM
4. **Ensembling** — soft-voting ensemble combining CatBoost + LightGBM,
   averaging predicted probabilities
5. **Evaluation** — precision, recall, F1-score, and ROC-AUC on a held-out,
   untouched (non-SMOTE'd) test set

## Results

| Model               | ROC-AUC |
|---------------------|---------|
| Voting Ensemble      | 0.9972 |
| XGBoost               | 0.9968 |
| CatBoost              | 0.9959 |
| LightGBM              | 0.9938 |
| Random Forest         | 0.9926 |
| Logistic Regression   | 0.9601 |
| Decision Tree         | 0.9012 |
| KNN                    | 0.8997 |

ROC curve plots for every model are in [`results/`](results/).

The voting ensemble achieves 88% recall (catches 88% of real fraud) at 67%
precision — a deliberate trade-off, since missing real fraud is typically
more costly than a false alarm a human reviewer can dismiss.

## Tech stack

Python, Pandas, scikit-learn, imbalanced-learn (SMOTE), CatBoost, XGBoost,
LightGBM, Matplotlib, joblib

## Dataset

[Fraud Detection on Bank Payments](https://www.kaggle.com/code/turkayavci/fraud-detection-on-bank-payments/input)
(BankSim, simulated bank transaction data) — 594,643 transactions, 7,200
labeled fraudulent (~1.2%). Not included in this repo; download it from
Kaggle and place `bs140513_032310.csv` in the project root.

## Running it

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install pandas scikit-learn catboost xgboost lightgbm imbalanced-learn matplotlib joblib

# Full pipeline: trains all 8 models, saves ROC curves to results/
python fraud_detection.py

# Test the trained model on a single example transaction
python predict_transaction.py
```

`fraud_detection.py` trains and evaluates all models end to end (10–40
minutes depending on hardware). `predict_transaction.py` trains (or loads
a previously saved) CatBoost model and runs it against two example
transactions to demonstrate real-time prediction.

## Notes

This project was built as part of a team effort; this repo reflects my
individual contribution of [describe your specific role — e.g. running
and validating the full pipeline locally, model X, etc.].
