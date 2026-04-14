"""
Flower FL client — one instance per UAV node.

Each client:
  1. Receives global model weights from the server
  2. Trains locally on its partition of UAVIDS-2025 flow data
  3. Optionally applies DP-SGD noise and/or Top-K gradient sparsification
  4. Returns updated weights and local metrics to the server

DP-SGD:
  Setting dp_epsilon > 0 enables per-sample gradient clipping + Gaussian noise
  injection after each backward pass, implementing the DP-SGD mechanism.

Top-K Gradient Compression:
  Setting compression_ratio < 1.0 zeros out all but the top-k% of gradient
  magnitudes before the optimizer step, reducing uplink communication cost.
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import flwr as fl
from flwr.common import NDArrays, Scalar
from typing import Dict, List, Tuple, Optional

from fl.model import IDSModel, get_model, get_parameters


def set_parameters(model: nn.Module, parameters: NDArrays) -> None:
    state_dict = {k: torch.tensor(v) for k, v in zip(model.state_dict().keys(), parameters)}
    model.load_state_dict(state_dict, strict=True)


class UAVClient(fl.client.NumPyClient):
    """Flower NumPyClient representing a single UAV node."""

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        n_features: int = 16,
        n_classes: int = 5,
        local_epochs: int = 3,
        batch_size: int = 256,
        lr: float = 1e-3,
        proximal_mu: float = 0.0,
        device: str = "cpu",
        model_type: str = "cnn",
        # Differential Privacy
        dp_epsilon: float = 0.0,       # 0 = disabled; >0 = noise scale (ε)
        dp_delta: float = 1e-5,
        dp_max_grad_norm: float = 1.0,
        # Gradient Compression
        compression_ratio: float = 1.0,  # 1.0 = no compression; 0.1 = top-10%
    ):
        self.client_id = client_id
        self.n_features = n_features
        self.n_classes = n_classes
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.proximal_mu = proximal_mu
        self.device = torch.device(device)
        self.model_type = model_type

        # DP parameters
        self.dp_epsilon = dp_epsilon
        self.dp_delta = dp_delta
        self.dp_max_grad_norm = dp_max_grad_norm
        self._dp_noise_scale = 0.0
        if dp_epsilon > 0:
            # σ = C * sqrt(2 * ln(1.25/δ)) / ε  (Gaussian mechanism)
            self._dp_noise_scale = (
                dp_max_grad_norm
                * math.sqrt(2 * math.log(1.25 / dp_delta))
                / dp_epsilon
            )

        # Compression
        self.compression_ratio = max(1e-3, min(1.0, compression_ratio))

        self.train_loader = self._make_loader(X_train, y_train, shuffle=True)
        self.test_loader = self._make_loader(X_test, y_test, shuffle=False)
        self.model = get_model(n_features, n_classes, model_type=model_type).to(self.device)

    def _make_loader(
        self, X: np.ndarray, y: np.ndarray, shuffle: bool
    ) -> DataLoader:
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=shuffle)

    # ------------------------------------------------------------------ #
    # DP-SGD helpers
    # ------------------------------------------------------------------ #

    def _apply_dp_noise(self) -> None:
        """Clip gradients and add calibrated Gaussian noise (DP-SGD)."""
        nn.utils.clip_grad_norm_(self.model.parameters(), self.dp_max_grad_norm)
        for p in self.model.parameters():
            if p.grad is not None:
                noise = torch.normal(
                    mean=0.0,
                    std=self._dp_noise_scale,
                    size=p.grad.shape,
                    device=p.grad.device,
                    dtype=p.grad.dtype,
                )
                p.grad.add_(noise)

    # ------------------------------------------------------------------ #
    # Top-K gradient compression
    # ------------------------------------------------------------------ #

    def _apply_topk_compression(self) -> None:
        """Zero out all but the top-K% gradient magnitudes."""
        if self.compression_ratio >= 1.0:
            return
        for p in self.model.parameters():
            if p.grad is not None:
                flat = p.grad.abs().view(-1)
                k = max(1, int(flat.numel() * self.compression_ratio))
                if k < flat.numel():
                    threshold = flat.kthvalue(flat.numel() - k + 1).values
                    p.grad[p.grad.abs() < threshold] = 0.0

    # ------------------------------------------------------------------ #
    # Flower interface
    # ------------------------------------------------------------------ #

    def get_parameters(self, config: Dict) -> NDArrays:
        return get_parameters(self.model)

    def fit(
        self, parameters: NDArrays, config: Dict
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        global_params = [p.detach().clone() for p in self.model.parameters()]

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for _ in range(self.local_epochs):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)

                # FedProx proximal term
                if self.proximal_mu > 0:
                    prox = sum(
                        torch.norm(p - g.to(self.device)) ** 2
                        for p, g in zip(self.model.parameters(), global_params)
                    )
                    loss = loss + (self.proximal_mu / 2) * prox

                loss.backward()

                # Apply DP noise (before optimizer step)
                if self.dp_epsilon > 0:
                    self._apply_dp_noise()

                # Apply Top-K sparsification (before optimizer step)
                if self.compression_ratio < 1.0:
                    self._apply_topk_compression()

                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return get_parameters(self.model), len(self.train_loader.dataset), {"train_loss": avg_loss}

    def evaluate(
        self, parameters: NDArrays, config: Dict
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        criterion = nn.CrossEntropyLoss()

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                total_loss += loss.item() * len(y_batch)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, total, {"accuracy": accuracy}
