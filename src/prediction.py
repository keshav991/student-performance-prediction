import joblib
import pandas as pd
from pathlib import Path

from src.feature_engineering import engineer_features


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "student_performance_model.joblib"
)

model = joblib.load(MODEL_PATH)


def predict_performance(student_data: dict) -> float:

    df = pd.DataFrame([student_data])

    df = engineer_features(df)

    df = df[list(model.feature_names_in_)]

    prediction = model.predict(df)[0]

    return round(float(prediction), 2)