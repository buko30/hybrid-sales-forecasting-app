# forecasting/models/baseline.py

import numpy as np

class MeanBaseline:
    """
    Very simple baseline model:
    - During training (fit), it looks at y_train and remembers the mean value.
    - During prediction, it returns that same mean for every input row.
    """

    def __init__(self):
        # We will store the mean value here after calling fit()
        self.mean_value = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        "Train" the model:
        - X is the input features (we don't actually use it here)
        - y is the target values (sales_units)
        We compute and remember the mean of y.
        """
        # y is a NumPy array of all training sales
        self.mean_value = float(y.mean())

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions:
        - X is the input features for which we want predictions.
        We ignore X and just return an array filled with mean_value.
        """
        if self.mean_value is None:
            raise ValueError("You must call fit() before predict().")

        # X.shape[0] is the number of rows we need predictions for
        n_rows = X.shape[0]
        return np.full(shape=(n_rows,), fill_value=self.mean_value, dtype=float)
