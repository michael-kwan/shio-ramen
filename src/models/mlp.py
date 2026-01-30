"""Simple MLP baseline on flat bout features.

Provides a feedforward neural network comparison point between
logistic regression and the sequence models (GRU/Transformer).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.features.schema import BOUT_FEATURE_NAMES


class BoutFlatDataset(Dataset):
    """Dataset of (feature_vector, label) for flat models."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SumoMLP(nn.Module):
    """Simple feedforward network on flat bout features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def train_mlp(
    train_ds: BoutFlatDataset,
    val_ds: BoutFlatDataset | None = None,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    dropout: float = 0.3,
) -> SumoMLP:
    """Train MLP baseline. Returns trained model."""
    from src.models.evaluate import evaluate_predictions

    input_dim = train_ds.X.shape[1]
    model = SumoMLP(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"MLP: input={input_dim}, hidden={hidden_dim}, dropout={dropout}, params={param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.BCELoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n = 0
        for X, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1

        msg = f"Epoch {epoch+1:2d}/{epochs} - train_loss: {total_loss/max(n,1):.4f}"

        if val_ds is not None:
            model.eval()
            with torch.no_grad():
                vp = model(val_ds.X).numpy()
                vl = val_ds.y.numpy()
                metrics = evaluate_predictions(vl, vp)
                val_loss = metrics["log_loss"]
                msg += f" - val_loss: {val_loss:.4f} - val_acc: {metrics['accuracy']:.4f}"
                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    torch.save(model.state_dict(), "models/mlp_best.pt")
                    msg += " *"
                else:
                    patience_counter += 1

        print(msg)
        if patience_counter >= 8:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if val_ds is not None:
        from pathlib import Path
        best_path = Path("models/mlp_best.pt")
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, weights_only=True))

    return model
