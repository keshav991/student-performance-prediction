import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["parent_education_mean"] = (
        df["Medu"] + df["Fedu"]
    ) / 2

    df["alcohol_index"] = (
        df["Dalc"] + df["Walc"]
    ) / 2

    df["support_count"] = (
        df[["schoolsup", "famsup", "paid"]]
        .eq("yes")
        .sum(axis=1)
    )

    df["prior_failure_flag"] = (
        df["failures"] > 0
    ).astype(int)

    df["log_absences"] = np.log1p(
        df["absences"]
    )

    df["study_travel_code_gap"] = (
        df["studytime"] - df["traveltime"]
    )

    return df