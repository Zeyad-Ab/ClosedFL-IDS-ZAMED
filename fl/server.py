"""
Flower FL server for ClosedFL-IDS.

Runs federated learning rounds using the selected aggregation strategy,
collects per-round metrics, and optionally hooks into the NS-3 bridge
for the closed-loop feedback phase.
"""

import os
import json
import numpy as np
import torch
import flwr as fl
from flwr.common import Metrics
from typing import Dict, List, Optional, Tuple

from fl.model import get_model, get_parameters
from fl.strategy import get_strategy


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate client evaluation metrics weighted by number of samples."""
    total = sum(n for n, _ in metrics)
    acc = sum(n * m.get("accuracy", 0.0) for n, m in metrics) / max(total, 1)
    return {"accuracy": acc}


def run_fl_server(
    n_clients: int,
    n_rounds: int,
    strategy_name: str = "fedavg",
    proximal_mu: float = 0.01,
    n_features: int = 16,
    n_classes: int = 5,
    results_dir: str = "results",
    min_available_clients: int = 2,
) -> Dict:
    """
    Launches an in-process Flower simulation server.
    Returns history dict with per-round accuracy.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Initial model parameters for the strategy
    model = get_model(n_features, n_classes)
    init_params = fl.common.ndarrays_to_parameters(get_parameters(model))

    strategy = get_strategy(
        strategy_name,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_available_clients,
        min_evaluate_clients=min_available_clients,
        min_available_clients=min_available_clients,
        initial_parameters=init_params,
        evaluate_metrics_aggregation_fn=weighted_average,
        proximal_mu=proximal_mu if strategy_name == "fedprox" else 0.0,
    )

    history = fl.server.History()
    return strategy, history


class RoundMetricsCollector:
    """Collects accuracy per FL round for plotting."""

    def __init__(self) -> None:
        self.accuracies: List[float] = []
        self.losses: List[float] = []

    def on_round_end(self, round_num: int, accuracy: float, loss: float = 0.0) -> None:
        self.accuracies.append(accuracy)
        self.losses.append(loss)
        print(f"  [server] Round {round_num:3d} — accuracy: {accuracy:.4f}")

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"accuracy": self.accuracies, "loss": self.losses}, f, indent=2)
        print(f"[server] Saved metrics to {path}")
