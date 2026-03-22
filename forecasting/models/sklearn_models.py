# forecasting/models/sklearn_models.py

from typing import Optional
import numpy as np
from sklearn.linear_model import LinearRegression

class SklearnRegressorWrapper:
    """
    Wraps a scikit-learn regression model so it has:
    - fit(X, y)
    - predict(X)
    like our MeanBaseline model.

    By default, it uses LinearRegression.
    """

    def __init__(self, model: Optional[object] = None, name: str = "linear_regression"):
        self.name = name
        # If no model is provided, use a simple LinearRegression
        self.model = model if model is not None else LinearRegression()

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the underlying scikit-learn model on the given data.
        """
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Use the trained model to predict y for the given X.
        """
        return self.model.predict(X)
