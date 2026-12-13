import pandas as pd
import numpy as np

from src.feature_engineering import engineer_features
from src.prediction import predict_performance, model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "student_prepared" / "X_test_engineered.csv"
)

df = df.drop(columns=["row_id"])

engineered_columns = [
    "parent_education_mean",
    "alcohol_index",
    "support_count",
    "prior_failure_flag",
    "log_absences",
    "study_travel_code_gap"
]

raw_df = df.drop(columns=engineered_columns)

reconstructed = engineer_features(raw_df)

for col in engineered_columns:
    np.testing.assert_allclose(
        reconstructed[col],
        df[col]
    )

print("Feature engineering verified successfully!")

student = raw_df.iloc[0].to_dict()

prediction = predict_performance(student)

expected = model.predict(df.iloc[[0]])[0]

assert prediction == round(float(expected), 2)

print("Prediction verified successfully!")
print("Predicted Grade:", prediction, "/ 20")