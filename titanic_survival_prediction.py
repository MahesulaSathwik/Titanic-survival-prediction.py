"""
Titanic Survival Prediction — Logistic Regression
===================================================
Dataset : Kaggle "Titanic - Machine Learning from Disaster"
          https://www.kaggle.com/competitions/titanic/data
          (download train.csv and place it next to this script,
           or pass a custom path via TRAIN_CSV_PATH below)

Pipeline:
  1. Load data
  2. Clean data (handle missing values, drop useless columns)
  3. Feature engineering (encode categoricals, create new features)
  4. Feature selection
  5. Train/test split
  6. Train Logistic Regression model
  7. Evaluate (accuracy, confusion matrix, classification report)
  8. Visualize results (Matplotlib)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

# ----------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------
TRAIN_CSV_PATH = "train.csv"  # <-- update this path if needed
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ----------------------------------------------------------------------
# 2. DATA CLEANING
# ----------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Age: fill missing values with the median age per (Pclass, Sex) group
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda s: s.fillna(s.median())
    )
    df["Age"] = df["Age"].fillna(df["Age"].median())  # safety net

    # Embarked: fill missing with the most common port
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Fare: fill missing with median fare for that Pclass
    if df["Fare"].isna().any():
        df["Fare"] = df.groupby("Pclass")["Fare"].transform(
            lambda s: s.fillna(s.median())
        )

    # Cabin has too many missing values to impute meaningfully;
    # instead turn it into a binary "HasCabin" feature (done in feature_engineering)

    # Drop columns that aren't useful as raw features
    df = df.drop(columns=["Ticket"], errors="ignore")

    return df


# ----------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ----------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Family size & "is alone" flag
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Title extracted from Name (Mr, Mrs, Miss, Master, Rare...)
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]*)\.")
    rare_titles = df["Title"].value_counts()[df["Title"].value_counts() < 10].index
    df["Title"] = df["Title"].replace(rare_titles, "Rare")
    df["Title"] = df["Title"].replace(
        {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    )

    # Has cabin info (proxy for higher-fare / higher-deck passengers)
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    # Encode categoricals
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=True)

    return df


# ----------------------------------------------------------------------
# 4. FEATURE SELECTION
# ----------------------------------------------------------------------
def select_features(df: pd.DataFrame):
    drop_cols = ["PassengerId", "Name", "Cabin", "Survived"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df["Survived"]
    return X, y, feature_cols


# ----------------------------------------------------------------------
# 5-7. TRAIN + EVALUATE
# ----------------------------------------------------------------------
def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))

    return model, scaler, X_train, X_test, y_test, y_pred, y_proba


# ----------------------------------------------------------------------
# 8. VISUALIZATIONS
# ----------------------------------------------------------------------
def plot_results(model, X, feature_cols, y_test, y_pred, y_proba):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Died", "Survived"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title("Confusion Matrix")

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
    axes[1].set_title("ROC Curve")

    # Feature importance (logistic regression coefficients)
    coefs = pd.Series(model.coef_[0], index=feature_cols).sort_values()
    coefs.plot(kind="barh", ax=axes[2], color="steelblue")
    axes[2].set_title("Feature Coefficients (impact on survival)")
    axes[2].axvline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    plt.savefig("titanic_results.png", dpi=150)
    print("\nSaved visualization to titanic_results.png")
    plt.show()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    df = load_data(TRAIN_CSV_PATH)
    df = clean_data(df)
    df = engineer_features(df)
    X, y, feature_cols = select_features(df)

    model, scaler, X_train, X_test, y_test, y_pred, y_proba = train_and_evaluate(X, y)
    plot_results(model, X, feature_cols, y_test, y_pred, y_proba)


if __name__ == "__main__":
    main()
