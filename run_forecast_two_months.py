import numpy as np
import pandas as pd

from forecasting.data_loader import SalesDataset
from forecasting.features import add_time_features, to_numpy_X_y
from forecasting.models.baseline import MeanBaseline
from forecasting.models.sklearn_models import SklearnRegressorWrapper
from forecasting.models.torch_models import TorchRegressor
from forecasting.models.ensemble import EnsembleRegressor


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    mse = np.mean((y_pred - y_true) ** 2)
    return float(np.sqrt(mse))


if __name__ == "__main__":
    # 1) Load data and add time features
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()
    df = add_time_features(df)

    # 2) Define forecast horizon: last 2 calendar months
    max_date = df["date"].max()
    forecast_start = max_date - pd.DateOffset(months=2)

    # All rows AFTER forecast_start → forecast period
    forecast_mask = df["date"] > forecast_start
    forecast_df = df[forecast_mask].copy()

    # All rows ON or BEFORE forecast_start → history (we are "allowed" to use these)
    history_df = df[~forecast_mask].copy()

    print("Max date in data:        ", max_date.date())
    print("Forecast period starts:  ", forecast_start.date())
    print("History rows:            ", len(history_df))
    print("Forecast rows (2 months):", len(forecast_df))

    # 3) Inside history, make a train/validation split by time
    #    (this is the "validation processing" step)
    val_ratio = 0.2  # 20% of history for validation
    n_hist = len(history_df)
    val_size = int(n_hist * val_ratio)

    train_df = history_df.iloc[:-val_size]
    val_df = history_df.iloc[-val_size:]

    print("\nTrain rows:     ", len(train_df))
    print("Validation rows:", len(val_df))

    # 4) Convert to NumPy arrays
    X_train, y_train = to_numpy_X_y(train_df)
    X_val, y_val = to_numpy_X_y(val_df)
    X_hist, y_hist = to_numpy_X_y(history_df)       # full history (train+val)
    X_forecast, y_forecast_true = to_numpy_X_y(forecast_df)  # true y only for checking (in real life we wouldn't have it)

    input_dim = X_train.shape[1]

    # 5) Build models
    baseline = MeanBaseline()
    linear = SklearnRegressorWrapper(name="linear_regression")
    torch_model = TorchRegressor(
        input_dim=input_dim,
        hidden_dim=64,
        lr=1e-3,
        epochs=5,
        batch_size=512,
    )
    ensemble = EnsembleRegressor(
        models=[linear, torch_model],
        weights=None,
        name="ensemble_linear_torch",
    )

    models = {
        "baseline_mean": baseline,
        "linear_regression": linear,
        "torch_mlp": torch_model,
        "ensemble_linear_torch": ensemble,
    }

    # 6) Train on TRAIN, evaluate on VALIDATION
    val_results = {}

    for name, model in models.items():
        print(f"\n=== Training {name} on TRAIN, evaluating on VALIDATION ===")
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        score = rmse(y_val, y_val_pred)
        val_results[name] = score
        print(f"[{name}] validation RMSE: {score:.2f}")

    # 7) Pick best model based on validation RMSE
    best_name = min(val_results, key=val_results.get)
    best_score = val_results[best_name]
    best_model = models[best_name]

    print(f"\nBest model based on validation: {best_name} (RMSE={best_score:.2f})")

    # 8) Retrain best model on FULL HISTORY (train + val)
    print("\nRetraining best model on FULL HISTORY (no forecast rows)...")
    best_model.fit(X_hist, y_hist)

    # 9) Forecast the last 2 months
    y_forecast_pred = best_model.predict(X_forecast)

    # Attach predictions to forecast_df
    forecast_df = forecast_df.copy()
    forecast_df["predicted_sales"] = y_forecast_pred

    # 10) Aggregate forecast by product (not day by day)
    summary = (
        forecast_df
        .groupby(["product_id", "product_name"])
        [["sales_units", "predicted_sales"]]
        .sum()
        .reset_index()
    )

    print("\nTotal sales over FORECAST period (last 2 months), by product:")
    print(summary)
    summary.to_csv("data/forecast_summary_last2months.csv", index=False)
