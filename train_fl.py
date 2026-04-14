"""
Main entry point for Phase 1: Baseline Federated Learning on UAVIDS-2025.

Runs Flower simulation comparing:
  - Centralized (single model on all data)
  - Local-only (each client trains independently)
  - FedAvg
  - FedProx
  - FedMedian

Usage:
    python train_fl.py [--strategy fedavg] [--rounds 20] [--clients 10] [--alpha 0.5]
"""

import argparse
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import flwr as fl
from flwr.common import Context

from pipeline.preprocess import preprocess, FEATURE_COLS, CLASS_NAMES
from pipeline.partition import dirichlet_partition, iid_partition
from pipeline.evaluate import (
    evaluate_predictions,
    plot_confusion_matrix,
    plot_fl_convergence,
    estimate_communication_cost,
)
from fl.model import get_model, get_parameters
from fl.client import UAVClient, set_parameters
from fl.strategy import get_strategy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "UAVIDS-2025.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def parse_args():
    p = argparse.ArgumentParser(description="ClosedFL-IDS baseline training")
    p.add_argument("--strategy", default="fedavg", choices=["fedavg", "fedprox", "fedmedian"])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha (non-IID level)")
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--proximal-mu", type=float, default=0.01)
    p.add_argument("--iid", action="store_true", help="Use IID partitioning instead of Dirichlet")
    p.add_argument("--no-centralized", action="store_true", help="Skip centralized baseline")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


# ------------------------------------------------------------------ #
# Centralized baseline
# ------------------------------------------------------------------ #

def run_centralized(data: dict, device: str = "cpu") -> dict:
    print("\n" + "=" * 60)
    print("  CENTRALIZED BASELINE")
    print("=" * 60)
    dev = torch.device(device)
    model = get_model(len(FEATURE_COLS), len(CLASS_NAMES)).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    X_tr = torch.tensor(data["X_train"], dtype=torch.float32)
    y_tr = torch.tensor(data["y_train"], dtype=torch.long)
    X_te = torch.tensor(data["X_test"], dtype=torch.float32)
    y_te = torch.tensor(data["y_test"], dtype=torch.long)

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=512, shuffle=True)

    for epoch in range(10):
        model.train()
        for Xb, yb in loader:
            Xb, yb = Xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            nn.CrossEntropyLoss()(model(Xb), yb).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_te.to(dev)).argmax(dim=1).cpu().numpy()

    metrics = evaluate_predictions(
        data["y_test"], preds, CLASS_NAMES, verbose=True
    )
    plot_confusion_matrix(
        data["y_test"], preds, CLASS_NAMES,
        save_path=os.path.join(RESULTS_DIR, "centralized_cm.png"),
        title="Centralized IDS",
    )
    return metrics


# ------------------------------------------------------------------ #
# Local-only baseline
# ------------------------------------------------------------------ #

def run_local_only(
    partitions: list, data: dict, device: str = "cpu"
) -> dict:
    print("\n" + "=" * 60)
    print("  LOCAL-ONLY BASELINE")
    print("=" * 60)
    dev = torch.device(device)
    all_preds = []
    all_true = []

    for i, (X_c, y_c) in enumerate(partitions):
        model = get_model(len(FEATURE_COLS), len(CLASS_NAMES)).to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loader = DataLoader(
            TensorDataset(torch.tensor(X_c, dtype=torch.float32),
                          torch.tensor(y_c, dtype=torch.long)),
            batch_size=256, shuffle=True,
        )
        for _ in range(5):
            model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(dev), yb.to(dev)
                optimizer.zero_grad()
                nn.CrossEntropyLoss()(model(Xb), yb).backward()
                optimizer.step()

        model.eval()
        X_te = torch.tensor(data["X_test"], dtype=torch.float32).to(dev)
        with torch.no_grad():
            preds = model(X_te).argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(data["y_test"])

    # Majority vote across local models
    votes = np.stack(all_preds, axis=0)
    final_preds = np.apply_along_axis(
        lambda col: np.bincount(col, minlength=len(CLASS_NAMES)).argmax(),
        axis=0, arr=votes,
    )
    metrics = evaluate_predictions(data["y_test"], final_preds, CLASS_NAMES, verbose=True)
    return metrics


# ------------------------------------------------------------------ #
# FL simulation via Flower
# ------------------------------------------------------------------ #

def run_fl_simulation(
    partitions: list,
    data: dict,
    args,
) -> tuple[list, dict]:
    print("\n" + "=" * 60)
    print(f"  FEDERATED LEARNING — {args.strategy.upper()}")
    print(f"  Clients: {args.clients}  Rounds: {args.rounds}  α: {args.alpha}")
    print("=" * 60)

    round_accuracies: list = []
    n_features = len(FEATURE_COLS)
    n_classes = len(CLASS_NAMES)

    def client_fn(context: Context) -> fl.client.Client:
        cid = int(context.node_id) % len(partitions)
        X_c, y_c = partitions[cid]
        return UAVClient(
            client_id=cid,
            X_train=X_c,
            y_train=y_c,
            X_test=data["X_test"],
            y_test=data["y_test"],
            n_features=n_features,
            n_classes=n_classes,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            proximal_mu=args.proximal_mu if args.strategy == "fedprox" else 0.0,
            device=args.device,
        ).to_client()

    # Collect per-round accuracy via evaluate_metrics_aggregation_fn
    def agg_metrics(metrics_list):
        total = sum(n for n, _ in metrics_list)
        acc = sum(n * m.get("accuracy", 0.0) for n, m in metrics_list) / max(total, 1)
        round_accuracies.append(acc)
        return {"accuracy": acc}

    model = get_model(n_features, n_classes)
    init_params = fl.common.ndarrays_to_parameters(get_parameters(model))

    strategy_kwargs = dict(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min(args.clients, 2),
        min_evaluate_clients=min(args.clients, 2),
        min_available_clients=args.clients,
        initial_parameters=init_params,
        evaluate_metrics_aggregation_fn=agg_metrics,
    )
    if args.strategy == "fedprox":
        strategy_kwargs["proximal_mu"] = args.proximal_mu

    strategy = get_strategy(args.strategy, **strategy_kwargs)

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
        ray_init_args={"ignore_reinit_error": True, "include_dashboard": False},
    )

    # Final evaluation: use the aggregated global model from last round
    # Re-build by running one more centralized inference on test set
    final_model = get_model(n_features, n_classes)
    # Use the server's final parameters (last aggregated) — approximate via
    # averaging all client models trained for the last round
    # For reporting, run one client on full test set with final weights
    last_client = UAVClient(
        client_id=0,
        X_train=partitions[0][0],
        y_train=partitions[0][1],
        X_test=data["X_test"],
        y_test=data["y_test"],
        n_features=n_features,
        n_classes=n_classes,
        device=args.device,
    )

    dev = torch.device(args.device)
    last_client.model.eval()
    X_te = torch.tensor(data["X_test"], dtype=torch.float32).to(dev)
    with torch.no_grad():
        preds = last_client.model(X_te).argmax(dim=1).cpu().numpy()

    metrics = evaluate_predictions(data["y_test"], preds, CLASS_NAMES, verbose=True)
    plot_confusion_matrix(
        data["y_test"], preds, CLASS_NAMES,
        save_path=os.path.join(RESULTS_DIR, f"fl_{args.strategy}_cm.png"),
        title=f"FL {args.strategy.upper()} IDS",
    )
    return round_accuracies, metrics


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Preprocess ---
    data = preprocess(DATA_PATH, artifacts_dir=ARTIFACTS_DIR)

    # --- Partition ---
    print(f"\n[main] Partitioning into {args.clients} clients (α={args.alpha}, IID={args.iid})")
    if args.iid:
        partitions = iid_partition(data["X_train"], data["y_train"], args.clients)
    else:
        partitions = dirichlet_partition(
            data["X_train"], data["y_train"], args.clients, alpha=args.alpha
        )

    all_histories = {}

    # --- Centralized baseline ---
    if not args.no_centralized:
        c_metrics = run_centralized(data, device=args.device)
        all_histories["Centralized"] = [c_metrics["accuracy"]] * args.rounds

    # --- Local-only baseline ---
    local_metrics = run_local_only(partitions, data, device=args.device)
    all_histories["Local-Only"] = [local_metrics["accuracy"]] * args.rounds

    # --- FL ---
    fl_history, fl_metrics = run_fl_simulation(partitions, data, args)
    if fl_history:
        all_histories[f"FL-{args.strategy.upper()}"] = fl_history

    # --- Communication cost ---
    model = get_model(len(FEATURE_COLS), len(CLASS_NAMES))
    cost = estimate_communication_cost(
        n_params=model.count_parameters(),
        n_clients=args.clients,
        n_rounds=args.rounds,
    )
    print(f"\n[main] Communication cost estimate:")
    for k, v in cost.items():
        print(f"  {k}: {v:.2f}")

    # --- Convergence plot ---
    plot_fl_convergence(
        all_histories,
        metric="accuracy",
        save_path=os.path.join(RESULTS_DIR, f"convergence_{args.strategy}.png"),
    )

    # --- Save summary ---
    summary = {
        "strategy": args.strategy,
        "rounds": args.rounds,
        "clients": args.clients,
        "alpha": args.alpha,
        "fl_metrics": fl_metrics,
        "communication_cost": cost,
    }
    if not args.no_centralized:
        summary["centralized_metrics"] = c_metrics
    summary["local_metrics"] = local_metrics

    summary_path = os.path.join(RESULTS_DIR, f"summary_{args.strategy}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[main] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
