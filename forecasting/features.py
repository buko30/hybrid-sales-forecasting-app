# forecasting/features.py

import pandas as pd
import numpy as np
from typing import Tuple, List

# These are the columns we will use as inputs (features) for our models
FEATURE_COLUMNS: List[str] = [
    "store_id",
    "department_id",
    "product_id",
    "price",
    "promo",
    "stock",
    "day_of_week",
    "is_weekend",
    "month",
]

# This is the target column we want to predict
TARGET_COLUMN = "sales_units"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Take a DataFrame that has a 'date' column and add:
    - day_of_week (0=Monday,...,6=Sunday)
    - is_weekend (1 if Saturday/Sunday else 0)
    - month (1..12)
    """
    # Work on a copy so we don't accidentally modify the original df outside
    df = df.copy()

    # .dt is a pandas "accessor" for datetime columns
    df["day_of_week"] = df["date"].dt.weekday  # 0..6
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month

    return df


def to_numpy_X_y(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert the DataFrame into:
    - X: a NumPy array with only the feature columns
    - y: a NumPy array with the target column (sales_units)
    """
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df[TARGET_COLUMN].values.astype(np.float32)
    return X, y
