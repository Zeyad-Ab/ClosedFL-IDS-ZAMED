"""
closed_loop_sim.py — Phase 3: ClosedFL-IDS closed-loop co-simulation.

Orchestrates the full bidirectional feedback loop:
  1. Loads UAVIDS-2025 data (offline) or live NS-3 pipe (online)
  2. Runs FL rounds across T time-steps
  3. After each round: inference → blacklist → NS-3 routing feedback
  4. Tracks Time-to-Detection (TTD) and Network Health per round
  5. (Optional) Runs a Self-Healing Experiment: inject new attackers mid-sim
     and measure rounds until detection and network recovery

New metrics tracked (vs original):
  - ttd_per_client : dict[client_id → first round where ≥1 attack was masked]
  - network_health : per-round fraction of flows predicted as normal (health proxy)
  - PacketDropRate : per-round mean of the PacketDropRate feature for surviving flows

Usage (offline mode, no NS-3 required):
    python closed_loop_sim.py --mode offline

Usage (self-healing experiment):
    python closed_loop_sim.py --mode offline --self-heal

Usage (online mode, NS-3 must be running):
    # Terminal 1:
    ./ns3 run "scratch/fanet_sim --attackType=blackhole --simTime=300"
    # Terminal 2:
    python closed_loop_sim.py --mode online
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict, Optional, Tuple
import logging

from pipeline.preprocess import preprocess, FEATURE_COLS, CLASS_NAMES, ATTACK_CLASS_IDXS, NORMAL_CLASS_IDX
from pipeline.partition import dirichlet_partition
from pipeline.evaluate import (
    evaluate_predictions,
    plot_fl_convergence,
    plot_self_healing,
    measure_inference_latency,
)
from fl.model import get_model, get_parameters
from fl.client import UAVClient, set_parameters

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "UAVIDS-2025.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SIM_OUTPUT_DIR = os.path.join(BASE_DIR, "simulation_output")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [closed_loop] %(message)s")
logger = logging.getLogger(__name__)

ATTACK_CLASSES = set(ATTACK_CLASS_IDXS)
PACKET_DROP_RATE_IDX = FEATURE_COLS.index("PacketDropRate")


def parse_args():
    p = argparse.ArgumentParser(description="ClosedFL-IDS closed-loop simulation")
    p.add_argument("--mode", default="offline", choices=["offline", "online"],
                   help="offline=UAVIDS-2025 dataset only; online=live NS-3 pipe")
    p.add_argument("--rounds", type=int, default=20, help="Number of FL rounds")
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--fl-round-interval", type=int, default=5,
                   help="Online: trigger FL round every N flow batches")
    p.add_argument("--detection-threshold", type=float, default=0.7,
                   help="Minimum softmax confidence to blacklist an IP")
    p.add_argument("--device", default="cpu")
    p.add_argument("--self-heal", action="store_true",
                   help="Run self-healing injection experiment after standard sim")
    return p.parse_args()


# --------------------------------------------------------------------------
# Detection and blacklisting
# --------------------------------------------------------------------------

def detect_attacks(
    model: nn.Module,
    X: np.ndarray,
    src_ips: Optional[List[str]] = None,
    threshold: float = 0.7,
    device: str = "cpu",
) -> Dict:
    """
    Run inference on a batch of flow features.
    Returns predictions, confidence scores, and blacklisted IPs.
    """
    dev = torch.device(device)
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(dev)

    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1)
        confidence, predictions = probs.max(dim=1)

    predictions = predictions.cpu().numpy()
    confidence = confidence.cpu().numpy()

    blacklist_ips = []
    if src_ips is not None:
        for i, (pred, conf) in enumerate(zip(predictions, confidence)):
            if pred in ATTACK_CLASSES and conf >= threshold:
                if i < len(src_ips) and src_ips[i] not in blacklist_ips:
                    blacklist_ips.append(src_ips[i])

    return {
        "predictions": predictions,
        "confidence": confidence,
        "blacklist_ips": blacklist_ips,
    }


def _network_health_proxy(
    model: nn.Module,
    X_c: np.ndarray,
    threshold: float,
    device: str,
) -> Tuple[float, float]:
    """
    Compute network health metrics for one client's current time-step data.

    Returns:
        health_fraction : fraction of flows classified as Normal (0–1)
        mean_drop_rate  : mean PacketDropRate of all flows (pre-masking proxy)
    """
    if len(X_c) == 0:
        return 1.0, 0.0

    det = detect_attacks(model, X_c, threshold=threshold, device=device)
    n_normal = int((det["predictions"] == NORMAL_CLASS_IDX).sum())
    health = n_normal / len(X_c)
    mean_drop = float(X_c[:, PACKET_DROP_RATE_IDX].mean())
    return health, mean_drop


# --------------------------------------------------------------------------
# Offline simulation — FIXED: trains on full partitions; tracks TTD + health
# --------------------------------------------------------------------------

def run_offline_closed_loop(args) -> Dict:
    """
    Simulates the closed-loop with the static UAVIDS-2025 dataset.

    Each round:
      - Open-loop: trains on full client partition (no masking)
      - Closed-loop: trains on partition minus high-confidence attack flows
      - Tracks TTD (first round ≥1 attack flow is masked) per client
      - Tracks network health (fraction of normal flows) per round
    """
    logger.info("=== OFFLINE CLOSED-LOOP MODE ===")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(SIM_OUTPUT_DIR, exist_ok=True)

    data = preprocess(DATA_PATH, artifacts_dir=ARTIFACTS_DIR)
    X_all, y_all = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    partitions = dirichlet_partition(X_all, y_all, args.clients, alpha=args.alpha)

    T = args.rounds
    n_features = len(FEATURE_COLS)
    n_classes = len(CLASS_NAMES)
    dev = torch.device(args.device)

    # Initialize two independent models (open-loop and closed-loop)
    open_model = get_model(n_features, n_classes).to(dev)
    closed_model = get_model(n_features, n_classes).to(dev)
    open_params = get_parameters(open_model)
    closed_params = get_parameters(closed_model)

    # Per-client active masks over the FULL partition (not time-steps)
    active_masks = [np.ones(len(y_c), dtype=bool) for (_, y_c) in partitions]

    # Warm-start: no masking for first WARM_START_ROUNDS rounds
    WARM_START_ROUNDS = max(1, T // 5)

    history_open: List[float] = []
    history_closed: List[float] = []
    history_health: List[float] = []     # per-round fraction normal flows
    history_drop_rate: List[float] = []  # per-round mean PacketDropRate

    ttd_per_client: Dict[int, int] = {}  # client_id → first round with ≥1 mask

    logger.info(
        "Starting %d-round simulation | clients=%d | warm-start=%d | α=%.2f",
        T, args.clients, WARM_START_ROUNDS, args.alpha,
    )

    for r in range(T):
        is_warm = r < WARM_START_ROUNDS

        # ---- Open-loop: train on full partitions ----
        open_partitions = list(partitions)
        set_parameters(open_model, open_params)
        open_params = _fedavg_round(open_model, open_partitions, args)

        # ---- Closed-loop: train on masked partitions ----
        if is_warm:
            cl_partitions = list(partitions)
        else:
            cl_partitions = []
            for c, (X_c, y_c) in enumerate(partitions):
                mask = active_masks[c]
                X_m = X_c[mask] if mask.sum() > 0 else X_c
                y_m = y_c[mask] if mask.sum() > 0 else y_c
                cl_partitions.append((X_m, y_m))

        set_parameters(closed_model, closed_params)
        closed_params = _fedavg_round(closed_model, cl_partitions, args)
        set_parameters(closed_model, closed_params)

        # ---- Detection + TTD tracking ----
        new_blacklist = set()
        round_health_vals = []
        round_drop_vals = []

        for c, (X_c, y_c) in enumerate(partitions):
            if len(X_c) == 0:
                continue

            # Network health for this client
            h, dr = _network_health_proxy(
                closed_model, X_c, args.detection_threshold, args.device
            )
            round_health_vals.append(h)
            round_drop_vals.append(dr)

            # Masking update (only after warm-start)
            if not is_warm:
                det = detect_attacks(
                    closed_model, X_c,
                    threshold=args.detection_threshold,
                    device=args.device,
                )
                attack_mask = (
                    np.isin(det["predictions"], list(ATTACK_CLASSES))
                    & (det["confidence"] >= args.detection_threshold)
                )
                active_masks[c] = ~attack_mask

                n_masked = int(attack_mask.sum())
                if n_masked > 0:
                    logger.info("  Round %d | Client %d: masked %d/%d attack flows",
                                r + 1, c, n_masked, len(X_c))
                    # Record TTD for this client (first round with masking)
                    if c not in ttd_per_client:
                        ttd_per_client[c] = r + 1
                        logger.info("  [TTD] Client %d first detected at round %d", c, r + 1)

                    if n_masked > 5:
                        new_blacklist.add(f"192.168.0.{c + 1}")

        history_health.append(float(np.mean(round_health_vals)) if round_health_vals else 1.0)
        history_drop_rate.append(float(np.mean(round_drop_vals)) if round_drop_vals else 0.0)

        if new_blacklist:
            _write_blacklist(list(new_blacklist), os.path.join(SIM_OUTPUT_DIR, "blacklist.txt"))

        # ---- Evaluate on test set ----
        X_te_t = torch.tensor(X_test, dtype=torch.float32).to(dev)

        set_parameters(open_model, open_params)
        open_model.eval()
        with torch.no_grad():
            preds_open = open_model(X_te_t).argmax(dim=1).cpu().numpy()
        history_open.append(float((preds_open == y_test).mean()))

        closed_model.eval()
        with torch.no_grad():
            preds_closed = closed_model(X_te_t).argmax(dim=1).cpu().numpy()
        history_closed.append(float((preds_closed == y_test).mean()))

        logger.info(
            "  Round %d/%d: open=%.4f  closed=%.4f  health=%.4f  [warm=%s]",
            r + 1, T, history_open[-1], history_closed[-1],
            history_health[-1], is_warm,
        )

    # ---- Final evaluation ----
    closed_model.eval()
    with torch.no_grad():
        preds_final = closed_model(
            torch.tensor(X_test, dtype=torch.float32).to(dev)
        ).argmax(dim=1).cpu().numpy()

    final_metrics = evaluate_predictions(y_test, preds_final, CLASS_NAMES, verbose=True)

    # ---- Inference latency profiling ----
    latency = measure_inference_latency(closed_model, X_test[:1000], device=args.device)
    logger.info("Inference latency: %.4f ms/sample | %.1f samples/sec",
                latency["ms_per_sample"], latency["throughput_samples_per_sec"])

    # ---- TTD summary ----
    if ttd_per_client:
        ttd_values = list(ttd_per_client.values())
        logger.info("TTD summary: min=%d  mean=%.1f  max=%d rounds",
                    min(ttd_values), np.mean(ttd_values), max(ttd_values))
    else:
        logger.info("TTD: No attacks detected (check threshold or attack ratio)")

    # ---- Plots ----
    plot_fl_convergence(
        {"Open-Loop FL": history_open, "ClosedFL-IDS (Closed-Loop)": history_closed},
        metric="accuracy",
        save_path=os.path.join(RESULTS_DIR, "closed_loop_convergence.png"),
    )

    first_ttd_round = min(ttd_per_client.values()) if ttd_per_client else None
    plot_self_healing(
        history_accuracy=history_closed,
        history_health=history_health,
        injection_round=WARM_START_ROUNDS,  # treat warm-start end as "exposure" point
        ttd_round=first_ttd_round,
        save_path=os.path.join(RESULTS_DIR, "ttd_health.png"),
        title="ClosedFL-IDS: Detection & Network Health over Time",
    )

    results = {
        "mode": "offline",
        "rounds": T,
        "clients": args.clients,
        "alpha": args.alpha,
        "warm_start_rounds": WARM_START_ROUNDS,
        "final_metrics": final_metrics,
        "history_open_loop": history_open,
        "history_closed_loop": history_closed,
        "history_network_health": history_health,
        "history_packet_drop_rate": history_drop_rate,
        "ttd_per_client": {str(k): v for k, v in ttd_per_client.items()},
        "ttd_min": int(min(ttd_per_client.values())) if ttd_per_client else None,
        "ttd_mean": float(np.mean(list(ttd_per_client.values()))) if ttd_per_client else None,
        "inference_latency": latency,
    }
    with open(os.path.join(RESULTS_DIR, "closed_loop_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", os.path.join(RESULTS_DIR, "closed_loop_results.json"))

    return results


# --------------------------------------------------------------------------
# Self-Healing Experiment
# --------------------------------------------------------------------------

def run_self_healing_experiment(args) -> Dict:
    """
    Self-healing experiment: inject new attackers mid-simulation.

    Phase 1 (rounds 1 to T//2):
      Normal operation — some clients already have attack flows from the dataset,
      but no extra attackers are injected.

    Phase 2 (rounds T//2+1 to T):
      20% of normal flows in ALL client partitions are flipped to Blackhole Attack.
      Measures: rounds_to_detect (per client), rounds_to_recover (global health).

    Tracks both accuracy and network health, generates self_healing_experiment.png.
    """
    logger.info("=== SELF-HEALING INJECTION EXPERIMENT ===")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(SIM_OUTPUT_DIR, exist_ok=True)

    data = preprocess(DATA_PATH, artifacts_dir=ARTIFACTS_DIR)
    X_all, y_all = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    T = args.rounds
    injection_round = T // 2  # 1-indexed round where injection happens
    n_features = len(FEATURE_COLS)
    n_classes = len(CLASS_NAMES)
    dev = torch.device(args.device)

    partitions = dirichlet_partition(X_all, y_all, args.clients, alpha=args.alpha)
    WARM_START_ROUNDS = max(1, T // 5)

    # Build "injected" partitions: flip 20% of normal flows to Blackhole
    rng = np.random.default_rng(42)
    injected_partitions = []
    for X_c, y_c in partitions:
        y_new = y_c.copy()
        normal_idx = np.where(y_new == NORMAL_CLASS_IDX)[0]
        n_flip = int(len(normal_idx) * 0.20)
        if n_flip > 0:
            flip_idx = rng.choice(normal_idx, n_flip, replace=False)
            y_new[flip_idx] = ATTACK_CLASS_IDXS[0]  # Blackhole Attack
        injected_partitions.append((X_c, y_new))

    # Run experiment
    closed_model = get_model(n_features, n_classes).to(dev)
    closed_params = get_parameters(closed_model)
    active_masks = [np.ones(len(y_c), dtype=bool) for (_, y_c) in partitions]

    history_accuracy: List[float] = []
    history_health: List[float] = []
    ttd_after_injection: Dict[int, int] = {}  # client → round (relative to injection)
    pre_injection_health = []  # health during Phase 1

    logger.info(
        "T=%d | injection at round %d | clients=%d | WARM_START=%d",
        T, injection_round, args.clients, WARM_START_ROUNDS,
    )

    for r in range(T):
        is_injected = (r >= injection_round)
        is_warm = r < WARM_START_ROUNDS
        current_partitions = injected_partitions if is_injected else list(partitions)

        if is_warm:
            cl_partitions = current_partitions
        else:
            cl_partitions = []
            for c, (X_c, y_c) in enumerate(current_partitions):
                mask = active_masks[c]
                X_m = X_c[mask] if mask.sum() > 0 else X_c
                y_m = y_c[mask] if mask.sum() > 0 else y_c
                cl_partitions.append((X_m, y_m))

        set_parameters(closed_model, closed_params)
        closed_params = _fedavg_round(closed_model, cl_partitions, args)
        set_parameters(closed_model, closed_params)

        # Health + detection
        round_health = []
        for c, (X_c, y_c) in enumerate(current_partitions):
            if len(X_c) == 0:
                continue
            h, _ = _network_health_proxy(closed_model, X_c, args.detection_threshold, args.device)
            round_health.append(h)

            if not is_warm:
                det = detect_attacks(closed_model, X_c, threshold=args.detection_threshold,
                                     device=args.device)
                attack_mask = (
                    np.isin(det["predictions"], list(ATTACK_CLASSES))
                    & (det["confidence"] >= args.detection_threshold)
                )
                active_masks[c] = ~attack_mask

                # TTD after injection
                if is_injected and c not in ttd_after_injection and int(attack_mask.sum()) > 0:
                    ttd_after_injection[c] = r - injection_round + 1  # rounds since injection
                    logger.info(
                        "  [TTD post-injection] Client %d detected at +%d rounds",
                        c, ttd_after_injection[c],
                    )

        h_mean = float(np.mean(round_health)) if round_health else 1.0
        history_health.append(h_mean)

        if not is_injected:
            pre_injection_health.append(h_mean)

        # Accuracy
        closed_model.eval()
        with torch.no_grad():
            preds = closed_model(
                torch.tensor(X_test, dtype=torch.float32).to(dev)
            ).argmax(dim=1).cpu().numpy()
        acc = float((preds == y_test).mean())
        history_accuracy.append(acc)

        logger.info("  Round %d/%d: acc=%.4f  health=%.4f  [injected=%s]",
                    r + 1, T, acc, h_mean, is_injected)

    # Recovery round: first round after injection where health ≥ pre-injection baseline
    baseline_health = float(np.mean(pre_injection_health)) if pre_injection_health else 0.9
    recover_round = None
    for r in range(injection_round, T):
        if history_health[r] >= baseline_health * 0.95:
            recover_round = r + 1
            break

    # Plot
    first_ttd = (min(ttd_after_injection.values()) + injection_round
                 if ttd_after_injection else None)
    plot_self_healing(
        history_accuracy=history_accuracy,
        history_health=history_health,
        injection_round=injection_round,
        ttd_round=first_ttd,
        recover_round=recover_round,
        save_path=os.path.join(RESULTS_DIR, "self_healing_experiment.png"),
        title="Self-Healing Experiment: Mid-Sim Attack Injection",
    )

    results = {
        "T": T,
        "injection_round": injection_round,
        "attacker_fraction": 0.20,
        "history_accuracy": history_accuracy,
        "history_health": history_health,
        "ttd_after_injection": {str(k): v for k, v in ttd_after_injection.items()},
        "ttd_mean_rounds_after_injection": (
            float(np.mean(list(ttd_after_injection.values())))
            if ttd_after_injection else None
        ),
        "recovery_round": recover_round,
        "rounds_to_recover": (recover_round - injection_round) if recover_round else None,
        "baseline_health": baseline_health,
    }
    with open(os.path.join(RESULTS_DIR, "self_healing_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    logger.info(
        "Self-healing results saved. TTD mean=%.1f rounds, recovery at round %s",
        results["ttd_mean_rounds_after_injection"] or 0,
        recover_round,
    )
    return results


# --------------------------------------------------------------------------
# Online simulation (live NS-3 pipe)
# --------------------------------------------------------------------------

def run_online_closed_loop(args) -> None:
    """
    Online mode: waits for NS-3 to write flow_stats.csv, then runs
    FL inference and pushes blacklist back.
    """
    from simulation.ns3_bridge import NS3Bridge
    import pickle

    logger.info("=== ONLINE CLOSED-LOOP MODE ===")
    logger.info("Waiting for NS-3 simulation output at %s ...", SIM_OUTPUT_DIR)
    os.makedirs(SIM_OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    n_features = len(FEATURE_COLS)
    n_classes = len(CLASS_NAMES)
    global_model = get_model(n_features, n_classes).to(torch.device(args.device))

    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
    bridge = NS3Bridge(
        pipe_path=os.path.join(SIM_OUTPUT_DIR, "flow_stats.csv"),
        blacklist_path=os.path.join(SIM_OUTPUT_DIR, "blacklist.txt"),
        scaler_path=scaler_path if os.path.exists(scaler_path) else None,
    )
    bridge.start()

    online_buffer_X: List[np.ndarray] = []
    online_buffer_y: List[np.ndarray] = []
    batch_count = 0
    history = []

    try:
        while True:
            result = bridge.get_flow_batch(timeout=30.0)
            if result is None:
                logger.info("No new flow data (timeout). Simulation may have ended.")
                break

            X_batch, df_batch = result
            batch_count += 1
            logger.info("Batch %d: %d flows received", batch_count, len(X_batch))

            import pandas as pd
            src_ips = df_batch.get("SrcAddr", pd.Series([])).tolist() if hasattr(df_batch, "get") else []
            det = detect_attacks(
                global_model, X_batch,
                src_ips=src_ips,
                threshold=args.detection_threshold,
                device=args.device,
            )

            n_attacks = int(np.isin(det["predictions"], list(ATTACK_CLASSES)).sum())
            logger.info("  Detected %d/%d attack flows", n_attacks, len(X_batch))

            if det["blacklist_ips"]:
                bridge.push_blacklist(det["blacklist_ips"])

            online_buffer_X.append(X_batch)
            online_buffer_y.append(det["predictions"])

            if batch_count % args.fl_round_interval == 0:
                logger.info("Triggering FL round %d ...", batch_count // args.fl_round_interval)
                X_acc = np.concatenate(online_buffer_X, axis=0)
                y_acc = np.concatenate(online_buffer_y, axis=0)

                n_pts = len(X_acc)
                step = max(n_pts // args.clients, 1)
                live_partitions = [
                    (X_acc[i*step:(i+1)*step], y_acc[i*step:(i+1)*step])
                    for i in range(args.clients)
                ]
                new_params = _fedavg_round(global_model, live_partitions, args)
                set_parameters(global_model, new_params)
                logger.info("FL round complete.")
                online_buffer_X.clear()
                online_buffer_y.clear()

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        bridge.stop()


# --------------------------------------------------------------------------
# Shared FedAvg round (in-process, no Flower overhead)
# --------------------------------------------------------------------------

def _fedavg_round(
    global_model: nn.Module,
    partitions: list,
    args,
) -> list:
    """
    Run one in-process FedAvg round and return aggregated parameter list.
    """
    dev = torch.device(args.device)
    criterion = nn.CrossEntropyLoss()
    all_weights = []
    all_counts = []
    global_params = get_parameters(global_model)

    for X_c, y_c in partitions:
        if len(X_c) == 0:
            continue
        local_model = get_model(len(FEATURE_COLS), len(CLASS_NAMES)).to(dev)
        set_parameters(local_model, global_params)

        loader = DataLoader(
            TensorDataset(torch.tensor(X_c, dtype=torch.float32),
                          torch.tensor(y_c, dtype=torch.long)),
            batch_size=args.batch_size, shuffle=True,
        )
        optimizer = torch.optim.Adam(local_model.parameters(), lr=1e-3)
        local_model.train()

        for _ in range(args.local_epochs):
            for Xb, yb in loader:
                Xb, yb = Xb.to(dev), yb.to(dev)
                optimizer.zero_grad()
                criterion(local_model(Xb), yb).backward()
                optimizer.step()

        all_weights.append(get_parameters(local_model))
        all_counts.append(len(X_c))

    if not all_weights:
        return global_params

    total = sum(all_counts)
    return [
        sum(all_weights[j][i] * (all_counts[j] / total) for j in range(len(all_weights)))
        for i in range(len(all_weights[0]))
    ]


def _write_blacklist(ips: List[str], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for ip in ips:
            f.write(ip + "\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd
    args = parse_args()
    os.makedirs(SIM_OUTPUT_DIR, exist_ok=True)

    if args.mode == "offline":
        run_offline_closed_loop(args)
        if args.self_heal:
            run_self_healing_experiment(args)
    else:
        run_online_closed_loop(args)
