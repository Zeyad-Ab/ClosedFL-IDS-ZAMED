"""
Evaluation utilities for IDS experiments.

Computes per-class and macro metrics, generates confusion matrix,
tracks communication cost across FL rounds, and provides:
  - plot_self_healing()     : accuracy + network health around attack injection
  - measure_inference_latency() : ms/sample profiling
  - plot_multi_seed()       : shaded confidence interval convergence plot
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from typing import List, Dict, Optional, Tuple
import os

try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    verbose: bool = True,
) -> Dict:
    """Return accuracy, macro-F1, per-class F1, and full report."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Macro-F1 : {macro_f1:.4f}")
        print(f"{'='*60}")
        print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": {class_names[i]: float(per_class_f1[i]) for i in range(len(class_names))},
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str | None = None,
    title: str = "Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cmap="Blues",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[evaluate] Saved confusion matrix to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_fl_convergence(
    histories: Dict[str, List[float]],
    metric: str = "accuracy",
    save_path: str | None = None,
) -> None:
    """
    Plot metric vs FL round for multiple strategies.

    histories: {"FedAvg": [val_r1, val_r2, ...], "FedProx": [...], ...}
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, values in histories.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", label=label)

    ax.set_xlabel("FL Round")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"FL Convergence — {metric.capitalize()}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[evaluate] Saved convergence plot to {save_path}")
    else:
        plt.show()
    plt.close()


def estimate_communication_cost(
    n_params: int,
    n_clients: int,
    n_rounds: int,
    bytes_per_param: int = 4,
    compression_ratio: float = 1.0,
) -> Dict:
    """Estimate uplink + downlink bytes for one FL experiment."""
    model_bytes = n_params * bytes_per_param
    effective_uplink_bytes = model_bytes * compression_ratio
    uplink = effective_uplink_bytes * n_clients * n_rounds
    downlink = model_bytes * n_clients * n_rounds  # server always sends full model
    total = uplink + downlink
    return {
        "model_size_KB": model_bytes / 1024,
        "uplink_MB": uplink / (1024 ** 2),
        "downlink_MB": downlink / (1024 ** 2),
        "total_MB": total / (1024 ** 2),
        "compression_ratio": compression_ratio,
    }


# --------------------------------------------------------------------------
# NEW: Inference Latency Profiling
# --------------------------------------------------------------------------

def measure_inference_latency(
    model,
    X: np.ndarray,
    n_runs: int = 100,
    device: str = "cpu",
) -> Dict:
    """
    Measure inference latency of a PyTorch model on a given dataset.

    Args:
        model:  PyTorch nn.Module (already trained)
        X:      input features, shape (N, n_features)
        n_runs: number of timing repetitions for stable estimate
        device: torch device string

    Returns:
        dict with ms_per_sample, ms_per_batch, throughput_samples_per_sec
    """
    if not _TORCH:
        return {"error": "torch not available"}

    import torch
    dev = torch.device(device)
    model = model.to(dev).eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(dev)

    # Warm-up
    with torch.no_grad():
        for _ in range(5):
            _ = model(X_t[:1])

    # Batch timing
    times_batch = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(X_t)
            if device != "cpu":
                torch.cuda.synchronize()
            times_batch.append((time.perf_counter() - t0) * 1000)  # ms

    # Per-sample timing
    times_single = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(X_t[:1])
            if device != "cpu":
                torch.cuda.synchronize()
            times_single.append((time.perf_counter() - t0) * 1000)  # ms

    batch_ms = float(np.mean(times_batch))
    sample_ms = float(np.mean(times_single))
    n = len(X)

    return {
        "ms_per_batch": batch_ms,
        "ms_per_sample": batch_ms / max(n, 1),
        "ms_per_single_sample": sample_ms,
        "throughput_samples_per_sec": (n / (batch_ms / 1000)) if batch_ms > 0 else 0,
        "n_samples": n,
        "n_runs": n_runs,
    }


# --------------------------------------------------------------------------
# NEW: Self-Healing Visualization
# --------------------------------------------------------------------------

def plot_self_healing(
    history_accuracy: List[float],
    history_health: List[float],
    injection_round: int,
    ttd_round: Optional[int] = None,
    recover_round: Optional[int] = None,
    save_path: str = "results/self_healing.png",
    title: str = "Self-Healing Experiment",
) -> None:
    """
    Plot accuracy + network health over rounds with vertical event markers.

    Args:
        history_accuracy: per-round test accuracy (0–1)
        history_health:   per-round network health proxy (0–1, 1 = healthy)
        injection_round:  round when attackers were injected
        ttd_round:        round when detection first fired (Time-to-Detection)
        recover_round:    round when health returned to pre-injection baseline
        save_path:        output PNG path
        title:            plot title
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    rounds = list(range(1, len(history_accuracy) + 1))

    # Accuracy panel
    ax1.plot(rounds, [a * 100 for a in history_accuracy],
             color="#2ecc71", linewidth=2, label="Test Accuracy")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    # Health panel
    ax2.plot(rounds, [h * 100 for h in history_health],
             color="#3498db", linewidth=2, label="Network Health")
    ax2.set_ylabel("Network Health (%)")
    ax2.set_xlabel("FL Round")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    # Event markers
    for ax in [ax1, ax2]:
        ax.axvline(injection_round, color="#e74c3c", linestyle="--",
                   linewidth=1.5, label="Attack Injection" if ax is ax1 else "")
        if ttd_round is not None:
            ax.axvline(ttd_round, color="#f39c12", linestyle=":",
                       linewidth=1.5, label="Detection (TTD)" if ax is ax1 else "")
        if recover_round is not None:
            ax.axvline(recover_round, color="#9b59b6", linestyle="-.",
                       linewidth=1.5, label="Recovery" if ax is ax1 else "")

    ax1.legend(loc="lower right", fontsize=8)

    # Annotation: TTD lag
    if ttd_round is not None:
        lag = ttd_round - injection_round
        ax1.annotate(
            f"TTD lag: {lag} rounds",
            xy=(ttd_round, history_accuracy[min(ttd_round - 1, len(history_accuracy) - 1)] * 100),
            xytext=(ttd_round + 1, 30),
            arrowprops=dict(arrowstyle="->", color="black"),
            fontsize=9,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Self-healing plot saved to {save_path}")


# --------------------------------------------------------------------------
# NEW: Multi-Seed Confidence Interval Plot
# --------------------------------------------------------------------------

def plot_multi_seed(
    histories_by_seed: Dict[str, List[List[float]]],
    metric: str = "accuracy",
    save_path: str = "results/multiseed_ci.png",
    title: Optional[str] = None,
) -> None:
    """
    Plot convergence curves with shaded 95% confidence intervals across seeds.

    Args:
        histories_by_seed: {label: [[round values for seed 0], [seed 1], ...]}
        metric: name of metric for y-axis label
        save_path: output PNG path
        title: plot title (auto-generated if None)
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(histories_by_seed)))

    for (label, seed_histories), color in zip(histories_by_seed.items(), colors):
        if not seed_histories:
            continue
        arr = np.array(seed_histories)  # shape: (n_seeds, n_rounds)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        rounds = np.arange(1, len(mean) + 1)

        ax.plot(rounds, mean * 100, color=color, linewidth=2, label=label)
        ax.fill_between(
            rounds,
            (mean - 1.96 * std / np.sqrt(len(seed_histories))) * 100,
            (mean + 1.96 * std / np.sqrt(len(seed_histories))) * 100,
            color=color, alpha=0.2,
        )

    ax.set_xlabel("FL Round")
    ax.set_ylabel(f"{metric.capitalize()} (%)")
    ax.set_title(title or f"Multi-Seed Evaluation — {metric.capitalize()} (95% CI)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Multi-seed CI plot saved to {save_path}")
