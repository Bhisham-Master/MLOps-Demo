from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd

MODEL_PATH = Path("models") / "titanic_pipeline.pkl"

# Order of input features expected by the model
FEATURE_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

_pipeline = None  # lazy-loaded global


def load_model():
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run `python -m src.train` first."
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_single(feature_dict: Dict) -> Tuple[int, float]:
    """
    feature_dict should contain keys:
    Pclass, Sex, Age, SibSp, Parch, Fare, Embarked

    Returns:
        (predicted_class, probability_of_survival)
    """
    model = load_model()

    # Ensure correct column order & single-row DataFrame
    df = pd.DataFrame([{col: feature_dict[col] for col in FEATURE_COLS}])

    proba = model.predict_proba(df)[0][1]  # probability of Survived = 1
    pred = int(proba >= 0.5)

    return pred, float(proba)
