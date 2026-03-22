import numpy as np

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


def prepare_data(csv_path: str, test_ratio: float = 0.2):
    """
    End-to-end data preparation:
    - load CSV with pandas (via SalesDataset)
    - add time features
    - split train/test by time
    - convert to X_train, y_train, X_test, y_test (NumPy)
    """
    # Load raw data (pandas DataFrame)
    dataset = SalesDataset(csv_path=csv_path)
    df = dataset.load()

    # Add calendar features (still a DataFrame)
    df = add_time_features(df)

    # Train/test split by time
    n_rows = len(df)
    test_size = int(n_rows * test_ratio)
    train_df = df.iloc[:-test_size]
    test_df = df.iloc[-test_size:]

    # Convert to NumPy arrays for ML models
    X_train, y_train = to_numpy_X_y(train_df)
    X_test, y_test = to_numpy_X_y(test_df)

    return X_train, y_train, X_test, y_test


def build_models(input_dim: int):
    """
    Create all the models we want to train/evaluate.
    Returns a dict: name -> model_instance.
    """
    models = {}

    # Baseline
    models["baseline_mean"] = MeanBaseline()

    # Linear Regression (scikit-learn)
    models["linear_regression"] = SklearnRegressorWrapper(name="linear_regression")

    # Torch neural network (you can tweak hyperparameters later)
    models["torch_mlp"] = TorchRegressor(
        input_dim=input_dim,
        hidden_dim=64,
        lr=1e-3,
        epochs=5,
        batch_size=512,
    )

    # Ensemble of Linear + Torch
    # (note: baseline is not included because it's too simple)
    # The actual model instances will be wired in the main block
    # after we've created linear + torch.
    # For now, we leave a placeholder - we'll override this in main.
    models["ensemble_linear_torch"] = None  # to be set later

    return models


def run_experiment(csv_path: str = "data/sales_history.csv"):
    # 1) Prepare data
    X_train, y_train, X_test, y_test = prepare_data(csv_path)
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    input_dim = X_train.shape[1]

    # 2) Build models
    models = build_models(input_dim)

    # 3) Fix the ensemble now that we have real model instances
    linear_model = models["linear_regression"]
    torch_model = models["torch_mlp"]

    # Replace the placeholder with a real ensemble
    models["ensemble_linear_torch"] = EnsembleRegressor(
        models=[linear_model, torch_model],
        weights=None,
        name="ensemble_linear_torch",
    )

    # 4) Train and evaluate all models
    results = {}

    for name, model in models.items():
        if model is None:
            continue  # skip placeholders if any

        print(f"\n=== Training model: {name} ===")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        model_rmse = rmse(y_test, y_pred)
        results[name] = model_rmse
        print(f"[{name}] RMSE on test: {model_rmse:.2f}")

    # 5) Print summary sorted by RMSE (best first)
    print("\n=== Summary (sorted by RMSE, lower is better) ===")
    for name, score in sorted(results.items(), key=lambda x: x[1]):
        print(f"{name:25s} -> RMSE = {score:.2f}")


if __name__ == "__main__":
    run_experiment()
