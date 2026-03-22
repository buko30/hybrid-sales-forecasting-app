import numpy as np

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y
from forecasting.models.baseline import MeanBaseline
from forecasting.models.sklearn_models import SklearnRegressorWrapper
from forecasting.models.torch_models import TorchRegressor


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = np.mean((y_pred - y_true) ** 2)
    return float(np.sqrt(mse))


if __name__ == "__main__":
    # 1) Load data
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()

    # 2) Add time features
    df = add_time_features(df)

    # 3) Train/test split (same logic as before)
    test_ratio = 0.2
    n_rows = len(df)
    test_size = int(n_rows * test_ratio)

    train_df = df.iloc[:-test_size]
    test_df = df.iloc[-test_size:]

    # 4) Convert to NumPy arrays
    X_train, y_train = to_numpy_X_y(train_df)
    X_test, y_test = to_numpy_X_y(test_df)

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    # 5) Baseline model
    baseline_model = MeanBaseline()
    baseline_model.fit(X_train, y_train)
    y_pred_baseline = baseline_model.predict(X_test)
    baseline_rmse = rmse(y_test, y_pred_baseline)
    print(f"\n[MeanBaseline] RMSE: {baseline_rmse:.2f}")

    # 6) Linear Regression model
    lr_model = SklearnRegressorWrapper()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    lr_rmse = rmse(y_test, y_pred_lr)
    print(f"[LinearRegression] RMSE: {lr_rmse:.2f}")

    # 7) Torch neural network model
    input_dim = X_train.shape[1]

    torch_model = TorchRegressor(
        input_dim=input_dim,
        hidden_dim=64,   # size of the hidden layer (you can tweak later)
        lr=1e-3,         # how fast it learns
        epochs=5,        # how many passes over the data
        batch_size=512,  # how many rows per training step
    )

    torch_model.fit(X_train, y_train)
    y_pred_torch = torch_model.predict(X_test)
    torch_rmse = rmse(y_test, y_pred_torch)
    print(f"[TorchMLP] RMSE: {torch_rmse:.2f}")
