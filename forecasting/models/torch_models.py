# forecasting/models/torch_models.py

from typing import Tuple
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class SalesMLP(nn.Module):
    """
    Simple feed-forward neural network (MLP) for regression.

    It takes a feature vector X (store, product, price, etc.)
    and outputs a single number: predicted sales_units.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # layer 1: input -> hidden
            nn.ReLU(),                         # activation: makes it non-linear
            nn.Linear(hidden_dim, 1),          # layer 2: hidden -> 1 output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: shape (batch_size, input_dim)
        # output: shape (batch_size,)
        out = self.net(x)        # shape (batch_size, 1)
        return out.squeeze(-1)   # make it (batch_size,)
    

class TorchRegressor:
    """
    Helper/wrapper around SalesMLP that:
    - accepts NumPy arrays (X, y)
    - converts them to PyTorch tensors
    - trains the network with mini-batches
    - provides .fit() and .predict() like other models
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        epochs: int = 5,
        batch_size: int = 512,
    ):
        self.model = SalesMLP(input_dim, hidden_dim)

        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        # Use GPU if available, otherwise CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Loss function: Mean Squared Error (same idea as before)
        self.loss_fn = nn.MSELoss()

        # Optimizer: Adam (gradient-based update rule)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the neural network on the given NumPy arrays.
        """
        # 1) Convert NumPy arrays to PyTorch tensors and move to device
        X_tensor = torch.from_numpy(X).float().to(self.device)
        y_tensor = torch.from_numpy(y).float().to(self.device)

        # 2) Wrap tensors in a Dataset and DataLoader for batching
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # 3) Training loop
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                # Reset gradients
                self.optimizer.zero_grad()

                # Forward: predictions
                preds = self.model(batch_X)

                # Compute loss (MSE)
                loss = self.loss_fn(preds, batch_y)

                # Backward: compute gradients
                loss.backward()

                # Take a step in the direction that reduces loss
                self.optimizer.step()

                # Accumulate loss for logging
                epoch_loss += loss.item() * batch_X.size(0)

            # Average loss over the whole dataset
            epoch_loss /= len(dataset)
            print(f"[TorchRegressor] Epoch {epoch+1}/{self.epochs}, Loss={epoch_loss:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Use the trained network to predict y for given X.
        """
        X_tensor = torch.from_numpy(X).float().to(self.device)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy()

        return preds
