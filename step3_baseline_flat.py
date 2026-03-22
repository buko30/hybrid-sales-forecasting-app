import numpy as np

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y


if __name__ == "__main__":
    # 1) Load the CSV into a DataFrame
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()

    print("Loaded data shape:", df.shape)

    # 2) Add time-based features (day_of_week, is_weekend, month)
    df = add_time_features(df)

    # 3) Split into train and test sets by time (last 20% = test)
    test_ratio = 0.2
    n_rows = len(df)
    test_size = int(n_rows * test_ratio)

    train_df = df.iloc[:-test_size]   # all rows except the last test_size
    test_df = df.iloc[-test_size:]    # the last test_size rows

    print("Train rows:", len(train_df))
    print("Test rows:", len(test_df))

    # 4) Convert train and test DataFrames to NumPy arrays (X, y)
    X_train, y_train = to_numpy_X_y(train_df)
    X_test, y_test = to_numpy_X_y(test_df)

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    # 5) Baseline model: always predict the mean of y_train
    mean_sales = float(y_train.mean())
    print("\nMean sales in training data:", mean_sales)

    # Create predictions for the test set: an array filled with mean_sales
    y_pred = np.full_like(y_test, fill_value=mean_sales)

    # 6) Evaluate with RMSE (Root Mean Squared Error)
    # RMSE = sqrt( mean( (y_pred - y_true)^2 ) )
    mse = np.mean((y_pred - y_test) ** 2)
    rmse = float(np.sqrt(mse))

    print("\nBaseline RMSE on test set:", rmse)
