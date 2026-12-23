"""PyTorch LSTM sequence classifier for turbofan failure prediction (CPU-friendly)."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(self.dropout(last)).squeeze(-1)


class LSTMSequenceClassifier:
    """Wrapper around PyTorch LSTM with deterministic training and early stopping."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 1,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 12,
        patience: int = 3,
        pos_weight: float | None = None,
        random_state: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.pos_weight = pos_weight
        self.random_state = random_state
        self.device = torch.device("cpu")
        self.net: _LSTMNet | None = None
        self.history_: list[dict[str, float]] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LSTMSequenceClassifier":
        set_seed(self.random_state)
        self.net = _LSTMNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        pw = self.pos_weight
        if pw is None:
            pos = float(np.sum(y_train == 1))
            neg = float(np.sum(y_train == 0))
            pw = max(neg / max(pos, 1.0), 1.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=self.device))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_state = None
        wait = 0
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            tr_losses = []
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                tr_losses.append(float(loss.item()))
            rec = {"epoch": float(epoch), "train_loss": float(np.mean(tr_losses))}

            if X_val is not None and y_val is not None:
                self.net.eval()
                with torch.no_grad():
                    xv = torch.tensor(X_val, dtype=torch.float32, device=self.device)
                    yv = torch.tensor(y_val, dtype=torch.float32, device=self.device)
                    v_loss = float(criterion(self.net(xv), yv).item())
                rec["val_loss"] = v_loss
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        self.history_.append(rec)
                        break
            self.history_.append(rec)

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("LSTMSequenceClassifier must be fitted before predict_proba.")
        self.net.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(X), 512):
                xb = torch.tensor(X[start : start + 512], dtype=torch.float32, device=self.device)
                p = torch.sigmoid(self.net(xb)).cpu().numpy()
                probs.append(p)
        p1 = np.concatenate(probs, axis=0).astype(np.float64)
        return np.column_stack([1.0 - p1, p1])
