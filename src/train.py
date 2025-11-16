import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# --------- Paths ---------
DATA_PATH = Path("data") / "Titanic-Dataset.xls"  # same name as in your screenshot
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "titanic_pipeline.pkl"

# --------- Config ---------
TARGET_COL = "Survived"
FEATURE_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def load_titanic(path: Path) -> pd.DataFrame:
    """
    Tries to read the Titanic dataset as Excel first, then as CSV if that fails.
    This handles cases where the file is actually CSV but named .xls.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.read_csv(path)

    return df


def build_pipeline(numeric_features, categorical_features) -> Pipeline:
    # Numeric preprocessing: impute missing with median
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    # Categorical preprocessing: impute missing with most frequent + one-hot encode
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Classifier
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ]
    )

    return pipeline


def main():
    print(f"Loading data from {DATA_PATH} ...")
    df = load_titanic(DATA_PATH)

    # Keep only required columns
    df = df[FEATURE_COLS + [TARGET_COL]].copy()

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    numeric_features = ["Age", "SibSp", "Parch", "Fare", "Pclass"]
    categorical_features = ["Sex", "Embarked"]

    pipeline = build_pipeline(numeric_features, categorical_features)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Evaluation
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred))

    # Save model
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel pipeline saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
