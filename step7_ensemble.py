import numpy as np

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y
from forecasting.models.baseline import MeanBaseline
from forecasting.models.sklearn_models import SklearnRegressorWrapper
from forecasting.models.torch_models import TorchRegressor
from forecasting.models.ensemble import EnsembleRegressor


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = np.mean((y_pred - y_true) ** 2)
    return float(np.sqrt(mse))


if __name__ == "__main__":
    # 1) Load data
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()

    # 2) Add time-based features
    df = add_time_features(df)

    # 3) Train/test split by time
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
    baseline = MeanBaseline()
    baseline.fit(X_train, y_train)
    y_pred_baseline = baseline.predict(X_test)
    baseline_rmse = rmse(y_test, y_pred_baseline)
    print(f"\n[MeanBaseline] RMSE: {baseline_rmse:.2f}")

    # 6) Linear Regression model
    linear = SklearnRegressorWrapper(name="linear_regression")
    linear.fit(X_train, y_train)
    y_pred_linear = linear.predict(X_test)
    linear_rmse = rmse(y_test, y_pred_linear)
    print(f"[LinearRegression] RMSE: {linear_rmse:.2f}")

    # 7) Torch neural network model
    input_dim = X_train.shape[1]
    torch_model = TorchRegressor(
        input_dim=input_dim,
        hidden_dim=64,
        lr=1e-3,
        epochs=5,
        batch_size=512,
    )
    torch_model.fit(X_train, y_train)
    y_pred_torch = torch_model.predict(X_test)
    torch_rmse = rmse(y_test, y_pred_torch)
    print(f"[TorchMLP] RMSE: {torch_rmse:.2f}")

    # 8) Ensemble: combine Linear + Torch (ignore baseline)
    ensemble = EnsembleRegressor(
        models=[linear, torch_model],
        weights=None,  # equal weights by default
        name="linear+torch_ensemble",
    )
    # Note: they are already fitted, but EnsembleRegressor.fit() would refit them if we called it.
    # We don't strictly need to call fit() again, but we can for clarity:
    # ensemble.fit(X_train, y_train)

    y_pred_ensemble = ensemble.predict(X_test)
    ensemble_rmse = rmse(y_test, y_pred_ensemble)
    print(f"[Ensemble Linear+Torch] RMSE: {ensemble_rmse:.2f}")
