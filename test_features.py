# test_features.py

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y, FEATURE_COLUMNS, TARGET_COLUMN

if __name__ == "__main__":
    # 1. Load data
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()

    print("Original columns:", list(df.columns))

    # 2. Add time-based features
    df_with_time = add_time_features(df)

    print("Columns after add_time_features:", list(df_with_time.columns))

    # 3. Convert to NumPy arrays
    X, y = to_numpy_X_y(df_with_time)

    print("\nShape of X (features):", X.shape)
    print("Shape of y (target):", y.shape)

    print("\nFirst row of X:", X[0])
    print("First value of y:", y[0])

    print("\nFeature columns used:", FEATURE_COLUMNS)
    print("Target column:", TARGET_COLUMN)
