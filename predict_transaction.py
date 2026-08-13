"""
Test the fraud model on a single new transaction.

Trains one fast, high-performing model (CatBoost) on the full dataset,
saves it so you don't have to retrain every time, then runs two example
transactions through it: one that looks normal, one that looks suspicious.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
import joblib
import os

DATA_PATH = "bs140513_032310.csv"
MODEL_PATH = "catboost_fraud_model.joblib"
ENCODERS_PATH = "label_encoders.joblib"

CATEGORICAL_FEATURES = ["customer", "gender", "zipcodeOri", "merchant", "zipMerchant", "category"]


def load_and_preprocess():
    data = pd.read_csv(DATA_PATH)
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].str.replace("'", "", regex=False)
    data["age"] = pd.to_numeric(data["age"].replace("U", None), errors="coerce")
    data["age"] = data["age"].fillna(data["age"].median())

    encoders = {}
    for feature in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        data[feature] = le.fit_transform(data[feature])
        encoders[feature] = le

    X = data.drop(columns=["fraud"])
    y = data["fraud"]
    return X, y, encoders


def train_or_load():
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH):
        print("Found saved model, loading instead of retraining...")
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        return model, encoders

    print("No saved model found, training CatBoost (takes a couple minutes)...")
    X, y, encoders = load_and_preprocess()
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_smote, y_train_smote = SMOTE(random_state=42).fit_resample(X_train, y_train)

    model = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=10, verbose=0, random_state=42)
    model.fit(X_train_smote, y_train_smote)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    print(f"Saved model -> {MODEL_PATH}\nSaved encoders -> {ENCODERS_PATH}")
    return model, encoders


def encode_value(encoder, value, feature_name):
    """Encode a value using a fitted LabelEncoder; falls back to 0 if it's an
    unseen category (e.g. a brand new merchant id not in the training data)."""
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    print(f"  (note: '{value}' for '{feature_name}' wasn't in training data, using fallback)")
    return 0


def predict_transaction(model, encoders, transaction, label):
    row = {
        "step": transaction["step"],
        "customer": encode_value(encoders["customer"], transaction["customer"], "customer"),
        "age": transaction["age"],
        "gender": encode_value(encoders["gender"], transaction["gender"], "gender"),
        "zipcodeOri": encode_value(encoders["zipcodeOri"], transaction["zipcodeOri"], "zipcodeOri"),
        "merchant": encode_value(encoders["merchant"], transaction["merchant"], "merchant"),
        "zipMerchant": encode_value(encoders["zipMerchant"], transaction["zipMerchant"], "zipMerchant"),
        "category": encode_value(encoders["category"], transaction["category"], "category"),
        "amount": transaction["amount"],
    }
    X_new = pd.DataFrame([row])
    prob_fraud = model.predict_proba(X_new)[0][1]
    prediction = "FRAUD" if prob_fraud >= 0.5 else "NOT FRAUD"

    print(f"\n--- {label} ---")
    print(f"  Amount: Rs.{transaction['amount']}, Category: {transaction['category']}")
    print(f"  Predicted: {prediction}  (fraud probability: {prob_fraud:.2%})")


def main():
    model, encoders = train_or_load()

    # A normal-looking transaction: small grocery-adjacent purchase
    normal_transaction = {
        "step": 100,
        "customer": "C1093826151",   # a real customer id from the dataset
        "age": 3,
        "gender": "M",
        "zipcodeOri": "28007",
        "merchant": "M348934600",
        "zipMerchant": "28007",
        "category": "es_transportation",
        "amount": 25.50,
    }

    # A suspicious-looking transaction: large amount in a high-risk category
    suspicious_transaction = {
        "step": 100,
        "customer": "C1093826151",
        "age": 3,
        "gender": "M",
        "zipcodeOri": "28007",
        "merchant": "M348934600",
        "zipMerchant": "28007",
        "category": "es_travel",       # travel/leisure categories have more fraud in this dataset
        "amount": 4500.00,             # much larger than typical
    }

    predict_transaction(model, encoders, normal_transaction, "Example 1: Normal-looking transaction")
    predict_transaction(model, encoders, suspicious_transaction, "Example 2: Suspicious-looking transaction")


if __name__ == "__main__":
    main()
