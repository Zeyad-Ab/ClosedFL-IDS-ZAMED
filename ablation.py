"""
ablation.py — Phase 4: Ablation study runner for ClosedFL-IDS.

Systematically sweeps:
  1. Strategy:         FedAvg vs FedProx vs FedMedian vs FedPer vs H-FL
  2. Non-IID level:    α ∈ {0.1, 0.3, 0.5, 1.0, 10.0}
  3. Attacker ratio:   {5%, 10%, 15%, 20%, 25%, 30%}
  4. Feedback mode:    open-loop vs closed-loop
  5. Differential Privacy: ε ∈ {0.5, 1.0, 2.0, 5.0, ∞}
  6. Model:            1D-CNN vs LSTM
  7. Personalization:  FedAvg vs FedPer at various α
  8. Hierarchy:        FedAvg vs H-FL
  9. Compression:      Top-K ratio ∈ {1%, 5%, 10%, 25%, 50%, 100%}
  10. Multi-seed:       5-seed CI evaluation

All results are saved to results/ablation/ as JSON + plots.

Usage:
    python ablation.py [--fast]     # fast = fewer rounds/clients
    python ablation.py              # full study
    python ablation.py --study dp  # single sweep
"""

import argparse
import math
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import logging
import time
from typing import Dict, List, Any, Optional, Callable

from pipeline.preprocess import preprocess, FEATURE_COLS, CLASS_NAMES, ATTACK_CLASS_IDXS, NORMAL_CLASS_IDX
from pipeline.partition import dirichlet_partition
from pipeline.evaluate import (
    evaluate_predictions,
    plot_confusion_matrix,
    plot_fl_convergence,
    estimate_communication_cost,
    measure_inference_latency,
    plot_multi_seed,
)
from pipeline.privacy import (
    compute_epsilon,
    privacy_noise_from_epsilon,
    sweep_dp_epsilon_vs_accuracy,
    plot_privacy_curve,
    compute_epsilon_curve,
)
from fl.model import get_model, get_parameters
from fl.client import UAVClient, set_parameters

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "UAVIDS-2025.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
ABLATION_DIR = os.path.join(BASE_DIR, "results", "ablation")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [ablation] %(message)s")
logger = logging.getLogger(__name__)

ATTACK_CLASSES = set(ATTACK_CLASS_IDXS)


def parse_args():
    p = argparse.ArgumentParser(description="ClosedFL-IDS ablation study")
    p.add_argument("--fast", action="store_true",
                   help="Use reduced rounds/clients for quick testing")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--study", default="all",
        choices=["all", "strategy", "alpha", "attacker", "feedback",
                 "dp", "models", "personalization", "hierarchy",
                 "compression", "multiseed"],
    )
    return p.parse_args()


# -------------------------------------------------------------------------
# Core training primitive (extended: supports model_type, dp, compression)
# -------------------------------------------------------------------------

def _train_client(
    global_params: List[np.ndarray],
    X_c: np.ndarray,
    y_c: np.ndarray,
    local_epochs: int,
    batch_size: int,
    dev: torch.device,
    proximal_mu: float,
    model_type: str,
    dp_epsilon: float,
    dp_delta: float,
    dp_max_grad_norm: float,
    compression_ratio: float,
) -> List[np.ndarray]:
    """Train one client locally and return parameter list."""
    criterion = nn.CrossEntropyLoss()

    dp_noise_scale = 0.0
    if dp_epsilon > 0:
        dp_noise_scale = (
            dp_max_grad_norm
            * math.sqrt(2.0 * math.log(1.25 / dp_delta))
            / dp_epsilon
        )

    local_model = get_model(len(FEATURE_COLS), len(CLASS_NAMES), model_type=model_type).to(dev)
    set_parameters(local_model, global_params)
    g_params = [p.detach().clone() for p in local_model.parameters()]

    loader = DataLoader(
        TensorDataset(torch.tensor(X_c, dtype=torch.float32),
                      torch.tensor(y_c, dtype=torch.long)),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    opt = torch.optim.Adam(local_model.parameters(), lr=1e-3)
    local_model.train()

    for _ in range(local_epochs):
        for Xb, yb in loader:
            Xb, yb = Xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = criterion(local_model(Xb), yb)

            if proximal_mu > 0:
                prox = sum(
                    torch.norm(p - g.to(dev)) ** 2
                    for p, g in zip(local_model.parameters(), g_params)
                )
                loss = loss + (proximal_mu / 2) * prox

            loss.backward()

            if dp_epsilon > 0:
                nn.utils.clip_grad_norm_(local_model.parameters(), dp_max_grad_norm)
                for param in local_model.parameters():
                    if param.grad is not None:
                        param.grad.add_(
                            torch.normal(0.0, dp_noise_scale,
                                         param.grad.shape, device=dev)
                        )

            if compression_ratio < 1.0:
                for param in local_model.parameters():
                    if param.grad is not None:
                        flat = param.grad.abs().view(-1)
                        k = max(1, int(flat.numel() * compression_ratio))
                        if k < flat.numel():
                            threshold = flat.kthvalue(flat.numel() - k + 1).values
                            param.grad[param.grad.abs() < threshold] = 0.0

            opt.step()

    return get_parameters(local_model), local_model


def fedavg_one_round(
    global_params: List[np.ndarray],
    partitions: list,
    local_epochs: int,
    batch_size: int,
    device: str,
    proximal_mu: float = 0.0,
    use_median: bool = False,
    model_type: str = "cnn",
    dp_epsilon: float = 0.0,
    dp_delta: float = 1e-5,
    dp_max_grad_norm: float = 1.0,
    compression_ratio: float = 1.0,
    strategy: str = "fedavg",
    n_clusters: int = 3,
) -> List[np.ndarray]:
    """Run one FL round in-process and return aggregated parameter list."""
    dev = torch.device(device)
    all_weights = []
    all_counts = []

    for X_c, y_c in partitions:
        if len(X_c) < 2:
            continue
        w, _ = _train_client(
            global_params, X_c, y_c, local_epochs, batch_size, dev,
            proximal_mu, model_type, dp_epsilon, dp_delta,
            dp_max_grad_norm, compression_ratio,
        )
        all_weights.append(w)
        all_counts.append(len(X_c))

    if not all_weights:
        return global_params

    n_layers = len(all_weights[0])

    # ---- FedMedian ----
    if use_median:
        return [
            np.median(np.stack([w[i] for w in all_weights], axis=0), axis=0)
            for i in range(n_layers)
        ]

    # ---- FedPer: average only shared (body) layers ----
    if strategy == "fedper":
        # Determine shared/personal split using model's _shared_keys
        ref_model = get_model(len(FEATURE_COLS), len(CLASS_NAMES), model_type=model_type)
        n_shared = len(ref_model._shared_keys)
        n_shared = min(n_shared, n_layers)

        total = sum(all_counts)
        aggregated_shared = [
            sum(all_weights[j][i] * (all_counts[j] / total) for j in range(len(all_weights)))
            for i in range(n_shared)
        ]
        # Personal layers: keep global params unchanged (server-side default)
        personal_layers = global_params[n_shared:]
        return aggregated_shared + list(personal_layers)

    # ---- Hierarchical FL ----
    if strategy == "hfl":
        # Assign clients to clusters by index
        clusters: Dict[int, List] = {k: [] for k in range(n_clusters)}
        for idx, (w, n) in enumerate(zip(all_weights, all_counts)):
            clusters[idx % n_clusters].append((w, n))

        cluster_aggs = []
        cluster_totals = []
        for cid, members in clusters.items():
            if not members:
                continue
            ct = sum(n for _, n in members)
            agg = [
                sum(w[i] * (n / ct) for w, n in members)
                for i in range(n_layers)
            ]
            cluster_aggs.append(agg)
            cluster_totals.append(ct)

        grand_total = sum(cluster_totals)
        return [
            sum(cluster_aggs[k][i] * (cluster_totals[k] / grand_total)
                for k in range(len(cluster_aggs)))
            for i in range(n_layers)
        ]

    # ---- FedAvg (default) ----
    total = sum(all_counts)
    return [
        sum(all_weights[j][i] * (all_counts[j] / total) for j in range(len(all_weights)))
        for i in range(n_layers)
    ]


# -------------------------------------------------------------------------
# Core experiment (FIXED: trains on full partitions, not time-step slices)
# -------------------------------------------------------------------------

def run_experiment(
    X_train, y_train, X_test, y_test,
    n_clients: int,
    n_rounds: int,
    alpha: float,
    strategy: str,
    attacker_ratio: float,
    closed_loop: bool,
    device: str,
    local_epochs: int = 3,
    batch_size: int = 256,
    proximal_mu: float = 0.01,
    detection_threshold: float = 0.7,
    warm_start_rounds: int = 3,
    model_type: str = "cnn",
    dp_epsilon: float = 0.0,
    dp_delta: float = 1e-5,
    dp_max_grad_norm: float = 1.0,
    compression_ratio: float = 1.0,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run one FL configuration and return metrics dict.

    FIX (convergence): Each client trains on its FULL partition every round.
    Closed-loop masking only removes flows the current model predicts as attacks
    (above detection_threshold) from the training data for that round.
    The first warm_start_rounds rounds are always open-loop (no masking).
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    partitions = dirichlet_partition(X_train, y_train, n_clients, alpha=alpha)

    # Inject synthetic attackers: flip some normal flows to Blackhole Attack
    if attacker_ratio > 0:
        rng = np.random.default_rng(seed if seed is not None else 42)
        new_partitions = []
        for X_c, y_c in partitions:
            y_c = y_c.copy()
            normal_idx = np.where(y_c == NORMAL_CLASS_IDX)[0]
            n_flip = int(len(normal_idx) * attacker_ratio)
            if n_flip > 0:
                flip_idx = rng.choice(normal_idx, n_flip, replace=False)
                y_c[flip_idx] = ATTACK_CLASS_IDXS[0]
            new_partitions.append((X_c, y_c))
        partitions = new_partitions

    dev = torch.device(device)
    global_model = get_model(len(FEATURE_COLS), len(CLASS_NAMES), model_type=model_type).to(dev)
    params = get_parameters(global_model)

    use_median = (strategy == "fedmedian")
    mu = proximal_mu if strategy == "fedprox" else 0.0

    history_acc = []
    # Per-client binary mask: True = include this sample in training
    active_masks = [np.ones(len(y_c), dtype=bool) for (_, y_c) in partitions]

    for r in range(n_rounds):
        # Build per-client training data for this round
        if closed_loop and r >= warm_start_rounds:
            step_partitions = []
            for c, (X_c, y_c) in enumerate(partitions):
                mask = active_masks[c]
                X_m = X_c[mask] if mask.sum() > 0 else X_c
                y_m = y_c[mask] if mask.sum() > 0 else y_c
                step_partitions.append((X_m, y_m))
        else:
            step_partitions = list(partitions)

        params = fedavg_one_round(
            params, step_partitions,
            local_epochs=local_epochs,
            batch_size=batch_size,
            device=device,
            proximal_mu=mu,
            use_median=use_median,
            model_type=model_type,
            dp_epsilon=dp_epsilon,
            dp_delta=dp_delta,
            dp_max_grad_norm=dp_max_grad_norm,
            compression_ratio=compression_ratio,
            strategy=strategy,
        )

        set_parameters(global_model, params)

        # Evaluate on test set
        global_model.eval()
        with torch.no_grad():
            preds = global_model(
                torch.tensor(X_test, dtype=torch.float32).to(dev)
            ).argmax(dim=1).cpu().numpy()
        acc = float((preds == y_test).mean())
        history_acc.append(acc)

        # Closed-loop: update masks for next round based on current model predictions
        if closed_loop and r >= warm_start_rounds - 1:
            global_model.eval()
            for c, (X_c, y_c) in enumerate(partitions):
                if len(X_c) == 0:
                    continue
                with torch.no_grad():
                    logits = global_model(
                        torch.tensor(X_c, dtype=torch.float32).to(dev)
                    )
                    probs = torch.softmax(logits, dim=1)
                    conf, pred_c = probs.max(dim=1)

                pred_c_np = pred_c.cpu().numpy()
                conf_np = conf.cpu().numpy()
                attack_mask = (
                    np.isin(pred_c_np, list(ATTACK_CLASSES))
                    & (conf_np >= detection_threshold)
                )
                # Keep flows NOT predicted as high-confidence attacks
                active_masks[c] = ~attack_mask

    # Final metrics
    global_model.eval()
    with torch.no_grad():
        preds_final = global_model(
            torch.tensor(X_test, dtype=torch.float32).to(dev)
        ).argmax(dim=1).cpu().numpy()

    from sklearn.metrics import f1_score, accuracy_score
    final_acc = float(accuracy_score(y_test, preds_final))
    final_f1 = float(f1_score(y_test, preds_final, average="macro", zero_division=0))

    comm_cost = estimate_communication_cost(
        global_model.count_parameters(), n_clients, n_rounds,
        compression_ratio=compression_ratio,
    )

    # Inference latency
    latency = measure_inference_latency(global_model, X_test[:500], device=device)

    return {
        "strategy": strategy,
        "alpha": alpha,
        "attacker_ratio": attacker_ratio,
        "closed_loop": closed_loop,
        "model_type": model_type,
        "dp_epsilon": dp_epsilon,
        "compression_ratio": compression_ratio,
        "final_accuracy": final_acc,
        "final_macro_f1": final_f1,
        "history_accuracy": history_acc,
        "communication_cost_MB": comm_cost["total_MB"],
        "ms_per_sample": latency.get("ms_per_sample", 0.0),
        "n_params": global_model.count_parameters(),
    }


# -------------------------------------------------------------------------
# Multi-seed wrapper
# -------------------------------------------------------------------------

def run_with_seeds(
    experiment_fn: Callable,
    n_seeds: int = 5,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run an experiment function with n_seeds different random seeds.
    Returns mean ± std for final metrics and per-seed history arrays.
    """
    all_results = []
    for seed in range(n_seeds):
        logger.info("  [seed %d/%d]", seed + 1, n_seeds)
        r = experiment_fn(**kwargs, seed=seed)
        all_results.append(r)

    final_accs = [r["final_accuracy"] for r in all_results]
    final_f1s = [r["final_macro_f1"] for r in all_results]
    histories = [r["history_accuracy"] for r in all_results]

    return {
        "final_accuracy_mean": float(np.mean(final_accs)),
        "final_accuracy_std": float(np.std(final_accs)),
        "final_macro_f1_mean": float(np.mean(final_f1s)),
        "final_macro_f1_std": float(np.std(final_f1s)),
        "history_accuracy_mean": [float(np.mean([h[i] for h in histories]))
                                   for i in range(len(histories[0]))],
        "history_accuracy_std": [float(np.std([h[i] for h in histories]))
                                  for i in range(len(histories[0]))],
        "per_seed_histories": histories,
        "n_seeds": n_seeds,
        # Carry forward other fields from last run
        "strategy": all_results[-1].get("strategy"),
        "alpha": all_results[-1].get("alpha"),
        "model_type": all_results[-1].get("model_type"),
        "communication_cost_MB": float(np.mean([r["communication_cost_MB"] for r in all_results])),
        # For backward compat with _save_and_plot
        "final_accuracy": float(np.mean(final_accs)),
        "final_macro_f1": float(np.mean(final_f1s)),
        "history_accuracy": [float(np.mean([h[i] for h in histories]))
                              for i in range(len(histories[0]))],
    }


# -------------------------------------------------------------------------
# Original ablation sweeps (fixed convergence)
# -------------------------------------------------------------------------

def sweep_strategies(data, cfg, n_seeds: int = 1) -> None:
    results = {}
    for strategy in ["fedavg", "fedprox", "fedmedian"]:
        logger.info("[strategy] %s", strategy)
        kwargs = dict(
            X_train=data["X_train"], y_train=data["y_train"],
            X_test=data["X_test"], y_test=data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy=strategy,
            attacker_ratio=0.1, closed_loop=True, device=cfg["device"],
        )
        if n_seeds > 1:
            r = run_with_seeds(run_experiment, n_seeds=n_seeds, **kwargs)
        else:
            r = run_experiment(**kwargs)
        results[strategy] = r

    _save_and_plot(results, "strategies",
                   plot_key="strategy",
                   title="Strategy Comparison (α=0.5, 10% attackers, closed-loop)")


def sweep_alpha(data, cfg, n_seeds: int = 1) -> None:
    alphas = [0.1, 0.3, 0.5, 1.0, 10.0]
    results = {}
    for alpha in alphas:
        logger.info("[alpha] α=%.1f", alpha)
        kwargs = dict(
            X_train=data["X_train"], y_train=data["y_train"],
            X_test=data["X_test"], y_test=data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=alpha, strategy="fedavg",
            attacker_ratio=0.0, closed_loop=False, device=cfg["device"],
        )
        if n_seeds > 1:
            r = run_with_seeds(run_experiment, n_seeds=n_seeds, **kwargs)
        else:
            r = run_experiment(**kwargs)
        results[f"α={alpha}"] = r

    _save_and_plot(results, "alpha",
                   plot_key="alpha",
                   title="Non-IID Level (α) vs Accuracy")


def sweep_attacker_ratio(data, cfg, n_seeds: int = 1) -> None:
    ratios = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    results_open = {}
    results_closed = {}
    for ratio in ratios:
        logger.info("[attacker_ratio] ratio=%.2f", ratio)
        for mode, store in [("open", results_open), ("closed", results_closed)]:
            kwargs = dict(
                X_train=data["X_train"], y_train=data["y_train"],
                X_test=data["X_test"], y_test=data["y_test"],
                n_clients=cfg["clients"], n_rounds=cfg["rounds"],
                alpha=0.5, strategy="fedavg",
                attacker_ratio=ratio,
                closed_loop=(mode == "closed"),
                device=cfg["device"],
            )
            if n_seeds > 1:
                r = run_with_seeds(run_experiment, n_seeds=n_seeds, **kwargs)
            else:
                r = run_experiment(**kwargs)
            label = f"{int(ratio*100)}% attackers"
            store[label] = r

    _save_and_plot(results_open, "attacker_open",
                   title="Attacker Ratio — Open-Loop")
    _save_and_plot(results_closed, "attacker_closed",
                   title="Attacker Ratio — Closed-Loop (ClosedFL-IDS)")


def sweep_feedback(data, cfg, n_seeds: int = 1) -> None:
    logger.info("[feedback] open-loop vs closed-loop")
    results = {}
    for closed, label in [(False, "Open-Loop FL"), (True, "ClosedFL-IDS")]:
        kwargs = dict(
            X_train=data["X_train"], y_train=data["y_train"],
            X_test=data["X_test"], y_test=data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy="fedavg",
            attacker_ratio=0.15, closed_loop=closed, device=cfg["device"],
        )
        if n_seeds > 1:
            r = run_with_seeds(run_experiment, n_seeds=n_seeds, **kwargs)
        else:
            r = run_experiment(**kwargs)
        results[label] = r

    histories = {k: v["history_accuracy"] for k, v in results.items()}
    from pipeline.evaluate import plot_fl_convergence
    plot_fl_convergence(
        histories, metric="accuracy",
        save_path=os.path.join(ABLATION_DIR, "feedback_comparison.png"),
    )
    _save(results, "feedback")


# -------------------------------------------------------------------------
# NEW sweeps
# -------------------------------------------------------------------------

def sweep_dp(data, cfg) -> None:
    """
    Sweep DP-SGD epsilon: {0.5, 1.0, 2.0, 5.0, ∞}.
    Generates accuracy vs ε bar chart + privacy budget curve.
    """
    epsilon_values = [0.5, 1.0, 2.0, 5.0, 100.0]  # 100 ≈ no DP
    results = {}
    accuracy_values = []

    for eps in epsilon_values:
        effective_eps = eps if eps < 100 else 0.0  # 0 = no DP in run_experiment
        label = f"ε={eps}" if eps < 100 else "No DP"
        logger.info("[DP] epsilon=%s", label)

        noise_mult = (
            privacy_noise_from_epsilon(effective_eps)
            if effective_eps > 0 else 0.0
        )

        r = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy="fedavg",
            attacker_ratio=0.1, closed_loop=False, device=cfg["device"],
            dp_epsilon=effective_eps,
        )
        results[label] = r
        accuracy_values.append(r["final_accuracy"])

    _save_and_plot(results, "dp_sweep", title="DP-SGD: Privacy Budget vs Accuracy")

    # Standalone DP tradeoff plot
    sweep_dp_epsilon_vs_accuracy(
        epsilon_values=epsilon_values,
        accuracy_values=accuracy_values,
        save_path=os.path.join(ABLATION_DIR, "dp_tradeoff.png"),
        save_json=os.path.join(ABLATION_DIR, "dp_tradeoff.json"),
    )

    # Privacy budget curve (for best model = No DP case, showing growth)
    n_train = len(data["X_train"])
    batch_size = 256
    sample_rate = batch_size / n_train
    local_epochs = 3
    batches_per_epoch = max(1, n_train // (cfg["clients"] * batch_size))

    # Use ε=1 as an example curve
    noise_mult_curve = privacy_noise_from_epsilon(1.0)
    rounds_list, eps_list = compute_epsilon_curve(
        max_rounds=cfg["rounds"],
        noise_multiplier=noise_mult_curve,
        delta=1e-5,
        sample_rate=sample_rate,
        local_epochs=local_epochs,
        batches_per_epoch=batches_per_epoch,
    )
    plot_privacy_curve(
        rounds_list, eps_list,
        accuracy_by_round=results.get("ε=1.0", {}).get("history_accuracy"),
        save_path=os.path.join(ABLATION_DIR, "privacy_curve.png"),
    )
    logger.info("[DP] Sweep complete")


def sweep_models(data, cfg) -> None:
    """
    Compare 1D-CNN vs LSTM on accuracy, F1, inference latency, parameter count.
    """
    results = {}
    latency_data = {}

    for mtype in ["cnn", "lstm"]:
        label = mtype.upper()
        logger.info("[models] %s", label)
        r = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy="fedavg",
            attacker_ratio=0.0, closed_loop=False, device=cfg["device"],
            model_type=mtype,
        )
        results[label] = r
        latency_data[label] = {
            "ms_per_sample": r["ms_per_sample"],
            "n_params": r["n_params"],
        }

    _save_and_plot(results, "model_comparison",
                   title="Model Architecture Comparison: 1D-CNN vs LSTM")

    # Save latency comparison
    with open(os.path.join(ABLATION_DIR, "model_latency.json"), "w") as f:
        json.dump(latency_data, f, indent=2)

    # Latency bar chart
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    labels = list(latency_data.keys())
    lats = [latency_data[k]["ms_per_sample"] for k in labels]
    params = [latency_data[k]["n_params"] for k in labels]

    axes[0].bar(labels, lats, color=["#3498db", "#e74c3c"])
    axes[0].set_ylabel("ms / sample")
    axes[0].set_title("Inference Latency")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(labels, params, color=["#2ecc71", "#f39c12"])
    axes[1].set_ylabel("Parameters")
    axes[1].set_title("Model Size (Parameters)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(ABLATION_DIR, "model_latency.png"), dpi=150)
    plt.close()
    logger.info("[models] Sweep complete")


def sweep_personalization(data, cfg) -> None:
    """
    Compare FedAvg vs FedPer at various non-IID levels.
    Shows pFL is more robust at low α (high non-IID).
    """
    alphas = [0.1, 0.3, 0.5, 1.0]
    results_fedavg = {}
    results_fedper = {}

    for alpha in alphas:
        label = f"α={alpha}"
        logger.info("[personalization] FedAvg α=%.1f", alpha)
        r_avg = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=alpha, strategy="fedavg",
            attacker_ratio=0.0, closed_loop=False, device=cfg["device"],
        )
        logger.info("[personalization] FedPer α=%.1f", alpha)
        # FedPer uses same run_experiment but strategy flag is set
        # (in-process version re-implements FedPer logic as shared-layers-only avg)
        r_per = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=alpha, strategy="fedper",
            attacker_ratio=0.0, closed_loop=False, device=cfg["device"],
        )
        results_fedavg[label] = r_avg
        results_fedper[label] = r_per

    # Comparison bar: FedAvg vs FedPer accuracy per alpha
    import matplotlib.pyplot as plt
    labels = list(results_fedavg.keys())
    avg_accs = [results_fedavg[k]["final_accuracy"] for k in labels]
    per_accs = [results_fedper[k]["final_accuracy"] for k in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [a * 100 for a in avg_accs], 0.35, label="FedAvg", color="#3498db")
    ax.bar(x + 0.2, [a * 100 for a in per_accs], 0.35, label="FedPer", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("FedAvg vs FedPer: Impact of Non-IID Level (α)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ABLATION_DIR, "personalization_comparison.png"), dpi=150)
    plt.close()

    _save({**{f"FedAvg_{k}": v for k, v in results_fedavg.items()},
           **{f"FedPer_{k}": v for k, v in results_fedper.items()}},
          "personalization")
    logger.info("[personalization] Sweep complete")


def sweep_hierarchy(data, cfg) -> None:
    """
    Compare FedAvg vs H-FL on accuracy and communication cost.
    """
    results = {}
    logger.info("[hierarchy] FedAvg vs H-FL")

    for strategy, label in [("fedavg", "FedAvg"), ("hfl", "H-FL (3 clusters)")]:
        r = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy=strategy,
            attacker_ratio=0.1, closed_loop=False, device=cfg["device"],
        )
        results[label] = r

    _save_and_plot(results, "hierarchy_comparison",
                   title="FedAvg vs Hierarchical FL")

    # Communication cost comparison
    import matplotlib.pyplot as plt
    labels = list(results.keys())
    costs = [results[k]["communication_cost_MB"] for k in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, costs, color=["#3498db", "#2ecc71"])
    ax.set_ylabel("Total Communication Cost (MB)")
    ax.set_title("FedAvg vs H-FL: Communication Cost")
    for bar, cost in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{cost:.2f} MB", ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ABLATION_DIR, "hierarchy_comm_cost.png"), dpi=150)
    plt.close()
    logger.info("[hierarchy] Sweep complete")


def sweep_compression(data, cfg) -> None:
    """
    Sweep Top-K compression ratios: {1%, 5%, 10%, 25%, 50%, 100%}.
    Produces accuracy-vs-communication tradeoff curve.
    """
    ratios = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
    results = {}

    for ratio in ratios:
        label = f"{int(ratio*100)}%"
        logger.info("[compression] Top-K=%s", label)
        r = run_experiment(
            data["X_train"], data["y_train"], data["X_test"], data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            alpha=0.5, strategy="fedavg",
            attacker_ratio=0.0, closed_loop=False, device=cfg["device"],
            compression_ratio=ratio,
        )
        results[label] = r

    _save_and_plot(results, "compression",
                   title="Top-K Gradient Compression vs Accuracy")

    # Accuracy vs communication cost scatter
    import matplotlib.pyplot as plt
    labels = list(results.keys())
    accs = [results[k]["final_accuracy"] * 100 for k in labels]
    costs = [results[k]["communication_cost_MB"] for k in labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    scatter = ax.scatter(costs, accs, c=np.arange(len(labels)),
                         cmap="RdYlGn", s=100, zorder=5)
    for i, (cost, acc, label) in enumerate(zip(costs, accs, labels)):
        ax.annotate(f"  {label}", (cost, acc), fontsize=9)
    ax.plot(costs, accs, "--", color="gray", alpha=0.5, zorder=4)
    ax.set_xlabel("Total Communication Cost (MB)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy–Communication Tradeoff (Top-K Compression)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ABLATION_DIR, "compression_tradeoff.png"), dpi=150)
    plt.close()
    logger.info("[compression] Sweep complete")


def sweep_multiseed(data, cfg, n_seeds: int = 5) -> None:
    """
    Multi-seed evaluation of key configurations.
    Produces shaded CI convergence plots.
    """
    configs = {
        "FedAvg (open-loop)": dict(
            strategy="fedavg", attacker_ratio=0.0, closed_loop=False, alpha=0.5
        ),
        "FedAvg (closed-loop)": dict(
            strategy="fedavg", attacker_ratio=0.15, closed_loop=True, alpha=0.5
        ),
        "FedMedian": dict(
            strategy="fedmedian", attacker_ratio=0.15, closed_loop=True, alpha=0.5
        ),
    }

    all_seed_histories: Dict[str, List[List[float]]] = {}
    summary = {}

    for label, extra_kwargs in configs.items():
        logger.info("[multiseed] %s (n_seeds=%d)", label, n_seeds)
        r = run_with_seeds(
            run_experiment,
            n_seeds=n_seeds,
            X_train=data["X_train"], y_train=data["y_train"],
            X_test=data["X_test"], y_test=data["y_test"],
            n_clients=cfg["clients"], n_rounds=cfg["rounds"],
            device=cfg["device"],
            **extra_kwargs,
        )
        all_seed_histories[label] = r["per_seed_histories"]
        summary[label] = {
            "final_accuracy_mean": r["final_accuracy_mean"],
            "final_accuracy_std": r["final_accuracy_std"],
            "final_macro_f1_mean": r["final_macro_f1_mean"],
            "final_macro_f1_std": r["final_macro_f1_std"],
        }

    _save(summary, "multiseed_summary")

    from pipeline.evaluate import plot_multi_seed
    plot_multi_seed(
        all_seed_histories,
        metric="accuracy",
        save_path=os.path.join(ABLATION_DIR, "multiseed_ci.png"),
        title=f"Multi-Seed Evaluation (n={n_seeds} seeds, 95% CI)",
    )
    logger.info("[multiseed] Sweep complete. Summary:")
    for label, s in summary.items():
        logger.info("  %s: acc=%.4f ± %.4f", label,
                    s["final_accuracy_mean"], s["final_accuracy_std"])


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def _save(results: dict, name: str) -> None:
    os.makedirs(ABLATION_DIR, exist_ok=True)
    path = os.path.join(ABLATION_DIR, f"{name}.json")

    def convert(obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, list):
            return [convert(x) for x in obj]
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    with open(path, "w") as f:
        json.dump(convert(results), f, indent=2)
    logger.info("Saved %s ablation results to %s", name, path)


def _save_and_plot(results: dict, name: str, plot_key: str = "", title: str = "") -> None:
    _save(results, name)
    histories = {k: v.get("history_accuracy", []) for k, v in results.items()}
    if any(histories.values()):
        from pipeline.evaluate import plot_fl_convergence
        plot_fl_convergence(
            histories, metric="accuracy",
            save_path=os.path.join(ABLATION_DIR, f"{name}_convergence.png"),
        )

    import matplotlib.pyplot as plt
    labels = list(results.keys())
    accs = [results[k].get("final_accuracy", 0.0) for k in labels]
    f1s = [results[k].get("final_macro_f1", 0.0) for k in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.5), 5))
    ax.bar(x - 0.2, [a * 100 for a in accs], 0.35, label="Accuracy (%)")
    ax.bar(x + 0.2, [f * 100 for f in f1s], 0.35, label="Macro-F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ABLATION_DIR, f"{name}_bar.png"), dpi=150)
    plt.close()
    logger.info("Saved %s bar chart", name)


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(ABLATION_DIR, exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "simulation_output"), exist_ok=True)

    logger.info("Loading and preprocessing UAVIDS-2025 ...")
    data = preprocess(DATA_PATH, artifacts_dir=ARTIFACTS_DIR)

    cfg = {
        "clients": 5 if args.fast else 10,
        "rounds": 5 if args.fast else 20,
        "device": args.device,
    }
    n_seeds = 2 if args.fast else 5
    logger.info(
        "Config: clients=%d  rounds=%d  fast=%s  device=%s",
        cfg["clients"], cfg["rounds"], args.fast, args.device,
    )

    # Original sweeps
    if args.study in ("all", "strategy"):
        logger.info("=== Strategy Sweep ===")
        sweep_strategies(data, cfg)

    if args.study in ("all", "alpha"):
        logger.info("=== Alpha (non-IID) Sweep ===")
        sweep_alpha(data, cfg)

    if args.study in ("all", "attacker"):
        logger.info("=== Attacker Ratio Sweep ===")
        sweep_attacker_ratio(data, cfg)

    if args.study in ("all", "feedback"):
        logger.info("=== Open-loop vs Closed-loop Feedback ===")
        sweep_feedback(data, cfg)

    # New sweeps
    if args.study in ("all", "dp"):
        logger.info("=== Differential Privacy Sweep ===")
        sweep_dp(data, cfg)

    if args.study in ("all", "models"):
        logger.info("=== Model Architecture Sweep ===")
        sweep_models(data, cfg)

    if args.study in ("all", "personalization"):
        logger.info("=== Personalization (FedPer) Sweep ===")
        sweep_personalization(data, cfg)

    if args.study in ("all", "hierarchy"):
        logger.info("=== Hierarchical FL Sweep ===")
        sweep_hierarchy(data, cfg)

    if args.study in ("all", "compression"):
        logger.info("=== Gradient Compression Sweep ===")
        sweep_compression(data, cfg)

    if args.study in ("all", "multiseed"):
        logger.info("=== Multi-Seed Evaluation ===")
        sweep_multiseed(data, cfg, n_seeds=n_seeds)

    logger.info("All ablation studies complete. Results in %s", ABLATION_DIR)


if __name__ == "__main__":
    main()
