# forecasting/models/ensemble.py

from typing import List, Optional
import numpy as np


class EnsembleRegressor:
    """
    Simple ensemble model that wraps multiple regression models
    (each must have fit(X, y) and predict(X)).

    It trains all models and then averages their predictions,
    optionally with weights.
    """

    def __init__(self, models: List[object], weights: Optional[List[float]] = None, name: str = "ensemble"):
        self.models = models
        self.name = name

        if weights is None:
            # If no weights provided, use equal weights
            self.weights = np.ones(len(models), dtype=float) / len(models)
        else:
            self.weights = np.array(weights, dtype=float)
            # Normalize weights so they sum to 1
            self.weights = self.weights / self.weights.sum()

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train all models in the ensemble on the same data.
        """
        for model in self.models:
            model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict with each model, then return the weighted average
        of their predictions.
        """
        # Collect predictions from each model
        preds_list = []
        for model in self.models:
            preds = model.predict(X)
            preds_list.append(preds)

        # Stack into a 2D array: shape = (n_models, n_samples)
        preds_array = np.stack(preds_list, axis=0)  # axis=0 → rows = models

        # Weighted average across models (axis=0)
        # weights: shape (n_models,)
        weighted_preds = np.average(preds_array, axis=0, weights=self.weights)

        return weighted_preds
