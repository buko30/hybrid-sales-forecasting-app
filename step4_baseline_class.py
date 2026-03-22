import numpy as np

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y
from forecasting.models.baseline import MeanBaseline


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error:
    sqrt( mean( (y_pred - y_true)^2 ) )
    """
    mse = np.mean((y_pred - y_true) ** 2)
    return float(np.sqrt(mse))


if __name__ == "__main__":
    # 1) Load the CSV into a DataFrame
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()

    # 2) Add time-based features
    df = add_time_features(df)

    # 3) Train/test split by time (same logic as before)
    test_ratio = 0.2
    n_rows = len(df)
    test_size = int(n_rows * test_ratio)

    train_df = df.iloc[:-test_size]
    test_df = df.iloc[-test_size:]

    # 4) Convert to NumPy arrays (X, y)
    X_train, y_train = to_numpy_X_y(train_df)
    X_test, y_test = to_numpy_X_y(test_df)

    # 5) Create the MeanBaseline model
    model = MeanBaseline()

    # "Train" it: it will compute mean(y_train)
    model.fit(X_train, y_train)

    # 6) Use the model to make predictions on the test set
    y_pred = model.predict(X_test)

    # 7) Evaluate with RMSE
    baseline_rmse = rmse(y_test, y_pred)

    print(f"Mean of y_train (stored in model): {model.mean_value:.2f}")
    print(f"Baseline RMSE on test set: {baseline_rmse:.2f}")
