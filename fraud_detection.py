"""
Credit Card / Bank Payment Fraud Detection
SMOTE-Enhanced Ensemble (CatBoost + LightGBM Soft Voting)

Local version — no Google Colab / Drive dependency.
Dataset: bs140513_032310.csv (Kaggle: Fraud Detection on Bank Payments)
Place this CSV in the same folder as this script before running.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from collections import Counter

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc

import matplotlib
matplotlib.use("Agg")  # save plots to file instead of popping up a window
import matplotlib.pyplot as plt
import os

DATA_PATH = "bs140513_032310.csv"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def save_roc(fpr, tpr, roc_auc, title, filename):
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f"ROC Curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(OUT_DIR, filename))
    plt.close()
    print(f"  saved plot -> {OUT_DIR}/{filename}")


def main():
    # ---------- 1. Load ----------
    print("Loading dataset...")
    data = pd.read_csv(DATA_PATH)
    print("Shape:", data.shape)

    # ---------- 2. Clean ----------
    # (uses a per-column loop instead of DataFrame.applymap, which was
    # removed in pandas 2.1+; this works on both old and new pandas)
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].str.replace("'", "", regex=False)
    data["age"] = data["age"].replace("U", None)
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["age"] = data["age"].fillna(data["age"].median())

    categorical_features = ["customer", "gender", "zipcodeOri", "merchant", "zipMerchant", "category"]
    label_encoders = {}
    for feature in categorical_features:
        label_encoders[feature] = LabelEncoder()
        data[feature] = label_encoders[feature].fit_transform(data[feature])

    X = data.drop(columns=["fraud"])
    y = data["fraud"]
    print("Preprocessing done.")

    # ---------- 3. Split + SMOTE ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print("Before SMOTE:", Counter(y_train))
    print("After SMOTE:", Counter(y_train_smote))

    results = {}

    # ---------- 4. CatBoost ----------
    print("\nTraining CatBoost...")
    catboost_model = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=10, verbose=0, random_state=42)
    catboost_model.fit(X_train_smote, y_train_smote)
    y_pred = catboost_model.predict(X_test)
    y_prob = catboost_model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred))
    roc_auc_cb = roc_auc_score(y_test, y_prob)
    print("ROC-AUC:", roc_auc_cb)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    save_roc(fpr, tpr, auc(fpr, tpr), "ROC Curve - CatBoost", "roc_catboost.png")
    results["CatBoost"] = roc_auc_cb

    # ---------- 5. XGBoost ----------
    print("\nTraining XGBoost...")
    xgboost_model = XGBClassifier(
        n_estimators=500, learning_rate=0.1, max_depth=10,
        random_state=42, eval_metric="logloss"
    )
    xgboost_model.fit(X_train_smote, y_train_smote)
    y_pred_xgb = xgboost_model.predict(X_test)
    y_prob_xgb = xgboost_model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred_xgb))
    roc_auc_xgb = roc_auc_score(y_test, y_prob_xgb)
    print("ROC-AUC:", roc_auc_xgb)
    fpr, tpr, _ = roc_curve(y_test, y_prob_xgb)
    save_roc(fpr, tpr, auc(fpr, tpr), "ROC Curve - XGBoost", "roc_xgboost.png")
    results["XGBoost"] = roc_auc_xgb

    # ---------- 6. LightGBM ----------
    print("\nTraining LightGBM...")
    lgbm_model = LGBMClassifier(n_estimators=500, learning_rate=0.1, max_depth=10, random_state=42)
    lgbm_model.fit(X_train_smote, y_train_smote)
    y_pred_lgbm = lgbm_model.predict(X_test)
    y_prob_lgbm = lgbm_model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred_lgbm))
    roc_auc_lgbm = roc_auc_score(y_test, y_prob_lgbm)
    print("ROC-AUC:", roc_auc_lgbm)
    fpr, tpr, _ = roc_curve(y_test, y_prob_lgbm)
    save_roc(fpr, tpr, auc(fpr, tpr), "ROC Curve - LightGBM", "roc_lightgbm.png")
    results["LightGBM"] = roc_auc_lgbm

    # ---------- 7. Soft Voting Ensemble (CatBoost + LightGBM) ----------
    print("\nTraining Soft Voting Ensemble (CatBoost + LightGBM)...")
    catboost_v = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=10, verbose=0, random_state=42)
    lgbm_v = LGBMClassifier(n_estimators=500, learning_rate=0.1, max_depth=10, random_state=42)
    voting_model = VotingClassifier(
        estimators=[("catboost", catboost_v), ("lightgbm", lgbm_v)],
        voting="soft"
    )
    voting_model.fit(X_train_smote, y_train_smote)
    y_pred_v = voting_model.predict(X_test)
    y_prob_v = voting_model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred_v))
    roc_auc_v = roc_auc_score(y_test, y_prob_v)
    print("ROC-AUC:", roc_auc_v)
    fpr, tpr, _ = roc_curve(y_test, y_prob_v)
    save_roc(fpr, tpr, auc(fpr, tpr), "ROC Curve - Voting Classifier", "roc_voting.png")
    results["Voting Ensemble"] = roc_auc_v

    # ---------- 8. Baseline comparisons ----------
    print("\nTraining baseline models (RF, Decision Tree, KNN, Logistic Regression)...")
    baselines = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    for name, model in baselines.items():
        print(f"\n--- {name} ---")
        model.fit(X_train_smote, y_train_smote)
        y_pred_b = model.predict(X_test)
        y_prob_b = model.predict_proba(X_test)[:, 1]
        print(classification_report(y_test, y_pred_b))
        roc_auc_b = roc_auc_score(y_test, y_prob_b)
        print("ROC-AUC:", roc_auc_b)
        fpr, tpr, _ = roc_curve(y_test, y_prob_b)
        fname = f"roc_{name.lower().replace(' ', '_')}.png"
        save_roc(fpr, tpr, auc(fpr, tpr), f"ROC Curve - {name}", fname)
        results[name] = roc_auc_b

    # ---------- 9. Summary ----------
    print("\n\n=== ROC-AUC Summary ===")
    for name, score in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"{name:20s}: {score:.4f}")


if __name__ == "__main__":
    main()
