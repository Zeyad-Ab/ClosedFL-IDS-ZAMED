"""
Non-IID data partitioning for federated learning.

Implements Dirichlet-based partitioning so each FL client receives a
heterogeneous label distribution that mimics realistic FANET deployments
where different UAVs observe different attack mixes.
"""

import numpy as np
from typing import List, Tuple


def dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    alpha: float = 0.5,
    min_samples: int = 10,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition (X, y) into n_clients subsets using a Dirichlet distribution.

    Lower alpha → more heterogeneous (non-IID).
    Higher alpha → more homogeneous (approaching IID).

    Returns a list of (X_client, y_client) tuples.
    """
    rng = np.random.default_rng(random_state)
    n_classes = len(np.unique(y))
    class_indices = [np.where(y == c)[0] for c in range(n_classes)]

    client_indices: List[List[int]] = [[] for _ in range(n_clients)]

    for cls_idx_list in class_indices:
        rng.shuffle(cls_idx_list)
        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        # Enforce minimum samples per class per client
        proportions = np.maximum(proportions, min_samples / len(cls_idx_list))
        proportions /= proportions.sum()

        splits = (np.cumsum(proportions) * len(cls_idx_list)).astype(int)
        splits[-1] = len(cls_idx_list)
        prev = 0
        for client_id, end in enumerate(splits):
            client_indices[client_id].extend(cls_idx_list[prev:end].tolist())
            prev = end

    partitions = []
    for idxs in client_indices:
        idxs_arr = np.array(idxs)
        partitions.append((X[idxs_arr], y[idxs_arr]))

    _print_stats(partitions, n_classes)
    return partitions


def _print_stats(partitions: List[Tuple[np.ndarray, np.ndarray]], n_classes: int) -> None:
    print(f"\n[partition] {len(partitions)} clients, {n_classes} classes")
    print(f"{'Client':>8} {'Samples':>8}  " + "  ".join(f"C{c}" for c in range(n_classes)))
    for i, (_, y_c) in enumerate(partitions):
        counts = [int(np.sum(y_c == c)) for c in range(n_classes)]
        bar = "  ".join(f"{c:4d}" for c in counts)
        print(f"  [{i:3d}]  {len(y_c):6d}  {bar}")


def iid_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Uniform IID partition for ablation baseline."""
    rng = np.random.default_rng(random_state)
    indices = np.arange(len(X))
    rng.shuffle(indices)
    splits = np.array_split(indices, n_clients)
    return [(X[s], y[s]) for s in splits]
