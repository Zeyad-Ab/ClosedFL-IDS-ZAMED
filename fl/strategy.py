"""
Custom aggregation strategies for UAVIDS-2025 federated learning.

Provides:
  - WeightedFedAvg      : standard FedAvg (sample-weighted average)
  - FedMedian           : coordinate-wise median (Byzantine-robust baseline)
  - FedProxStrategy     : FedAvg with proximal mu injected into fit config
  - FedPer              : Personalized FL — aggregates only shared conv body,
                          leaves each client's classifier head untouched
  - HierarchicalFedAvg  : Two-stage aggregation (intra-cluster → global)
                          reduces global communication rounds in FANETs
"""

import numpy as np
import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from typing import Dict, List, Optional, Tuple, Union


class WeightedFedAvg(fl.server.strategy.FedAvg):
    """Standard FedAvg with verbose per-round logging."""

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if failures:
            print(f"  [strategy] Round {server_round}: {len(failures)} client failure(s)")
        return params, metrics


class FedMedian(fl.server.strategy.FedAvg):
    """
    Coordinate-wise median aggregation — robust to up to 50% Byzantine clients.
    Replaces the weighted average with a per-parameter median.
    """

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        all_weights = [
            parameters_to_ndarrays(fit_res.parameters)
            for _, fit_res in results
        ]

        median_weights = [
            np.median(np.stack([w[i] for w in all_weights], axis=0), axis=0)
            for i in range(len(all_weights[0]))
        ]

        aggregated = ndarrays_to_parameters(median_weights)
        avg_loss = np.mean([
            fit_res.metrics.get("train_loss", 0.0)
            for _, fit_res in results
        ])
        print(f"  [FedMedian] Round {server_round} — avg train loss: {avg_loss:.4f}")
        return aggregated, {"train_loss": float(avg_loss)}


class FedProxStrategy(WeightedFedAvg):
    """FedAvg strategy that injects proximal_mu into fit_config."""

    def __init__(self, proximal_mu: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.proximal_mu = proximal_mu

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: fl.server.ClientManager,
    ):
        instructions = super().configure_fit(server_round, parameters, client_manager)
        return [
            (proxy, fit_ins.__class__(
                fit_ins.parameters,
                {**fit_ins.config, "proximal_mu": self.proximal_mu},
            ))
            for proxy, fit_ins in instructions
        ]


class FedPer(fl.server.strategy.FedAvg):
    """
    Personalized Federated Learning (FedPer).

    Aggregation is applied only to the shared body layers (e.g., conv_layers).
    Each client's personal classifier head is returned unchanged.

    The split is determined by `n_shared_arrays`: the first n_shared_arrays
    parameter arrays in the model's state_dict belong to the shared body.
    The remaining arrays form the personal head.

    For IDSModel (2 ConvBlocks with BatchNorm):
      conv_layers.0.net.0.weight, conv_layers.0.net.0.bias,
      conv_layers.0.net.1.weight, conv_layers.0.net.1.bias,
      conv_layers.0.net.1.running_mean, conv_layers.0.net.1.running_var,
      conv_layers.0.net.1.num_batches_tracked,
      conv_layers.1.net.0.weight, ... (7 more) = 14 arrays total

    n_shared_arrays is inferred on the first round from the received weights.
    """

    def __init__(self, n_shared_arrays: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        # If None, will be inferred as first half of layers (conv only)
        self._n_shared = n_shared_arrays
        # Store per-client personal heads: client_id → list of ndarrays
        self._personal_heads: Dict[str, List[np.ndarray]] = {}

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        # Unpack weights
        client_weights = []
        client_num_examples = []
        client_ids = []
        client_personal_heads = []

        for proxy, fit_res in results:
            weights = parameters_to_ndarrays(fit_res.parameters)
            n = fit_res.num_examples

            # Infer split on first round
            if self._n_shared is None:
                # Heuristic: shared = all conv/lstm layers (first 2/3 of arrays)
                self._n_shared = max(1, (len(weights) * 2) // 3)
                print(f"  [FedPer] Inferred n_shared_arrays = {self._n_shared} "
                      f"of {len(weights)} total")

            shared = weights[:self._n_shared]
            personal = weights[self._n_shared:]

            client_weights.append(shared)
            client_num_examples.append(n)
            client_ids.append(proxy.cid)
            client_personal_heads.append(personal)

            # Cache personal head per client for injection
            self._personal_heads[proxy.cid] = personal

        # Aggregate only shared weights (weighted average)
        total = sum(client_num_examples)
        aggregated_shared = [
            sum(
                w[i] * (n / total)
                for w, n in zip(client_weights, client_num_examples)
            )
            for i in range(len(client_weights[0]))
        ]

        # Use first client's personal head as a template for the global model
        # (personal heads are NOT sent globally — each client keeps its own)
        # We return shared + first client's head to maintain parameter count
        template_personal = client_personal_heads[0]
        global_params = aggregated_shared + list(template_personal)

        aggregated = ndarrays_to_parameters(global_params)
        avg_loss = float(np.mean([
            fit_res.metrics.get("train_loss", 0.0)
            for _, fit_res in results
        ]))
        print(f"  [FedPer] Round {server_round} — avg train loss: {avg_loss:.4f}, "
              f"shared layers aggregated, personal heads preserved")
        return aggregated, {"train_loss": avg_loss}


class HierarchicalFedAvg(fl.server.strategy.FedAvg):
    """
    Two-stage Hierarchical Federated Averaging (H-FL).

    Stage 1: Intra-cluster aggregation
      Clients are grouped into n_clusters clusters (by client_id % n_clusters).
      Within each cluster, a weighted average produces a cluster model.

    Stage 2: Inter-cluster aggregation
      Cluster models are averaged (weighted by total cluster samples) to
      produce the global model.

    In a real FANET deployment, Stage 1 would be handled by a designated
    cluster head UAV, reducing global-round bandwidth by ~(n_clients/n_clusters)x.
    """

    def __init__(self, n_clusters: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.n_clusters = n_clusters
        self._client_cid_map: Dict[str, int] = {}  # cid → sequential index

    def _get_client_index(self, cid: str) -> int:
        if cid not in self._client_cid_map:
            self._client_cid_map[cid] = len(self._client_cid_map)
        return self._client_cid_map[cid]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        # Assign clients to clusters
        clusters: Dict[int, List[Tuple[List[np.ndarray], int]]] = {
            k: [] for k in range(self.n_clusters)
        }
        for proxy, fit_res in results:
            idx = self._get_client_index(proxy.cid)
            cluster_id = idx % self.n_clusters
            weights = parameters_to_ndarrays(fit_res.parameters)
            clusters[cluster_id].append((weights, fit_res.num_examples))

        # Stage 1: intra-cluster weighted average
        cluster_aggregates = []
        cluster_totals = []
        for cid, members in clusters.items():
            if not members:
                continue
            total = sum(n for _, n in members)
            agg = [
                sum(w[i] * (n / total) for w, n in members)
                for i in range(len(members[0][0]))
            ]
            cluster_aggregates.append(agg)
            cluster_totals.append(total)

        # Stage 2: inter-cluster weighted average
        grand_total = sum(cluster_totals)
        global_weights = [
            sum(
                cluster_aggregates[k][i] * (cluster_totals[k] / grand_total)
                for k in range(len(cluster_aggregates))
            )
            for i in range(len(cluster_aggregates[0]))
        ]

        aggregated = ndarrays_to_parameters(global_weights)
        avg_loss = float(np.mean([
            fit_res.metrics.get("train_loss", 0.0)
            for _, fit_res in results
        ]))
        print(f"  [H-FL] Round {server_round} — {len(clusters)} clusters, "
              f"avg train loss: {avg_loss:.4f}")
        return aggregated, {"train_loss": avg_loss}


def get_strategy(name: str, **kwargs) -> fl.server.strategy.Strategy:
    """
    Factory: select a strategy by name.

    Valid names: 'fedavg', 'fedmedian', 'fedprox', 'fedper', 'hfl'
    """
    name = name.lower()
    if name == "fedavg":
        return WeightedFedAvg(**kwargs)
    elif name == "fedmedian":
        return FedMedian(**kwargs)
    elif name == "fedprox":
        mu = kwargs.pop("proximal_mu", 0.01)
        return FedProxStrategy(proximal_mu=mu, **kwargs)
    elif name == "fedper":
        n_shared = kwargs.pop("n_shared_arrays", None)
        return FedPer(n_shared_arrays=n_shared, **kwargs)
    elif name == "hfl":
        n_clusters = kwargs.pop("n_clusters", 3)
        return HierarchicalFedAvg(n_clusters=n_clusters, **kwargs)
    else:
        raise ValueError(
            f"Unknown strategy: {name}. "
            "Choose from: fedavg, fedmedian, fedprox, fedper, hfl"
        )
