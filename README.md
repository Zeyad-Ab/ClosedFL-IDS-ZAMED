# ClosedFL-IDS: Closed-Loop Federated Intrusion Detection for UAV Swarm Networks

A research implementation of a **bidirectional, closed-loop federated learning intrusion detection system** on the **UAVIDS-2025** dataset, with dynamic NS-3 co-simulation.

---

## Research Novelty

Existing federated IDS papers for FANETs (FL-IDS, FSFL-IDS, FedGraph-ID) all follow an **open-loop** approach: NS-3 generates data once, then FL runs separately. This project implements the first **closed-loop coupling** where:

1. NS-3 generates live flow statistics matching UAVIDS-2025 features
2. The FL model detects attacks in real-time
3. Detection results are written back to NS-3 as an IP blacklist
4. NS-3 adapts routing to isolate detected attackers
5. This changes the network traffic patterns → new training data for the next FL round

**Proposed title:** *ClosedFL-IDS: A Closed-Loop Dynamic Co-Simulation Framework for Adaptive Federated Intrusion Detection in UAV Swarm Networks*

**Key research questions:**
- Does routing adaptation based on FL detections improve convergence speed?
- How does the feedback loop affect non-IID data distribution drift over time?
- Can the system self-heal after injecting a new attacker mid-simulation?

---

## Dataset

**UAVIDS-2025** ([IEEE DataPort](https://ieee-dataport.org/documents/uavids-2025-benchmark-dataset-intrusion-detection-uav-networks-using-machine-learning) | [Zenodo](https://zenodo.org/records/15336998))

- **122,171** labeled network flow records
- **22 features** per flow (connection, traffic volume, performance metrics)
- **5 classes:** Normal Traffic, Blackhole Attack, Flooding Attack, Sybil Attack, Wormhole Attack
- Generated with NS-3.24, IEEE 802.11ac, AODV, extended BOID mobility, Nakagami-m channel
- Cite: Zeng et al., IEEE CNS 2025

---

## Project Structure

```
.
├── data/
│   └── UAVIDS-2025.csv          # Dataset (122,171 flow records)
├── fl/
│   ├── model.py                 # 1D-CNN classifier (~34K parameters)
│   ├── client.py                # Flower FL client (one per UAV)
│   ├── server.py                # Flower FL server + metrics collection
│   └── strategy.py              # FedAvg, FedProx, FedMedian strategies
├── pipeline/
│   ├── preprocess.py            # Data cleaning, scaling, label encoding
│   ├── partition.py             # Dirichlet non-IID partitioning
│   └── evaluate.py              # Metrics, confusion matrix, convergence plots
├── simulation/
│   ├── fanet_sim.cc             # NS-3 FANET simulation (BOID + attacks)
│   ├── ns3_bridge.py            # Python ↔ NS-3 file-based IPC bridge
│   └── flow_parser.py           # NS-3 FlowMonitor → UAVIDS-2025 features
├── train_fl.py                  # Phase 1: Offline FL baseline
├── closed_loop_sim.py           # Phase 3: Closed-loop co-simulation
├── ablation.py                  # Phase 4: Ablation study runner
├── artifacts/                   # Saved scaler + label encoder
├── results/                     # Plots and JSON metrics
│   └── ablation/                # Per-sweep ablation results
├── simulation_output/           # NS-3 pipe files + blacklist
└── requirements.txt
```

---

## Installation

```bash
# Use Python 3.12 (conda recommended)
pip install -r requirements.txt
```

For NS-3 simulation (Phase 2/3):
```bash
# Install NS-3 (≥3.38)
git clone https://gitlab.com/nsnam/ns-3-dev.git
cd ns-3-dev

# Copy simulation script
cp "/path/to/simulation/fanet_sim.cc" scratch/

# Build
./ns3 configure --enable-examples && ./ns3 build

# Optional: ns3-ai for shared-memory IPC (faster than file-based)
# https://github.com/DEFIANCE-project/ns3-ai
```

---

## Usage

### Phase 1 — Offline FL Baseline

Compare Centralized, Local-only, FedAvg, FedProx, FedMedian:

```bash
# FedAvg with non-IID partitioning (α=0.5), 10 clients, 20 rounds
python train_fl.py --strategy fedavg --rounds 20 --clients 10 --alpha 0.5

# FedProx
python train_fl.py --strategy fedprox --proximal-mu 0.01

# FedMedian (Byzantine-robust)
python train_fl.py --strategy fedmedian
```

### Phase 2/3 — Closed-Loop Co-Simulation

**Offline mode** (no NS-3 required, uses UAVIDS-2025 as sequential time steps):
```bash
python closed_loop_sim.py --mode offline --rounds 20 --clients 10 --alpha 0.5
```

**Online mode** (requires NS-3 running in parallel):
```bash
# Terminal 1: Start NS-3 simulation
cd ns-3-dev
./ns3 run "scratch/fanet_sim --attackType=blackhole --numNodes=20 --simTime=300 \
           --outputDir=/path/to/simulation_output"

# Terminal 2: Start FL closed-loop
python closed_loop_sim.py --mode online --clients 10
```

**Supported attack types:** `none`, `blackhole`, `wormhole`, `sybil`, `flooding`

### Phase 4 — Ablation Studies

```bash
# Full study (all 4 sweeps)
python ablation.py

# Quick test (5 clients, 5 rounds)
python ablation.py --fast

# Individual sweeps
python ablation.py --study strategy    # FedAvg vs FedProx vs FedMedian
python ablation.py --study alpha       # Non-IID level: α ∈ {0.1, 0.3, 0.5, 1.0, 10.0}
python ablation.py --study attacker    # Attacker ratio: 0%–30%
python ablation.py --study feedback    # Open-loop vs Closed-loop (ClosedFL-IDS)
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     NS-3 Simulation (C++)                       │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  FANET Topology  │→ │  FlowMonitor     │  │ AODV Routing │  │
│  │  (BOID mobility) │  │  (22 features)   │  │  Adaptor     │  │
│  └──────────────────┘  └────────┬─────────┘  └──────▲───────┘  │
└────────────────────────────────┼────────────────────┼──────────┘
                 flow_stats.csv  │                    │ blacklist.txt
                (every 5s)       │                    │ (attacker IPs)
┌───────────────────────────────▼────────────────────┼──────────┐
│                    Python FL Pipeline               │          │
│  ┌──────────────┐  ┌────────────────────────────┐  │          │
│  │  NS3Bridge   │→ │  Federated Learning        │  │          │
│  │  (ns3_bridge)│  │  ┌─────────┐ ┌─────────┐  │  │          │
│  └──────────────┘  │  │ Client 1│ │Client N │  │  │          │
│                    │  │ (UAV 1) │ │ (UAV N) │  │  │          │
│                    │  └────┬────┘ └────┬────┘  │  │          │
│                    │       └─────┬─────┘       │  │          │
│                    │  ┌──────────▼──────────┐  │  │          │
│                    │  │  FL Server (FedAvg) │  │  │          │
│                    │  └──────────┬──────────┘  │  │          │
│                    │  ┌──────────▼──────────┐  │  │          │
│                    │  │  Attack Detector    │──┼──┘          │
│                    │  └─────────────────────┘  │             │
│                    └────────────────────────────┘             │
└────────────────────────────────────────────────────────────────┘
```

---

## FL Model

**1D-CNN** (`fl/model.py`):
- Input: 16 flow features (FlowDuration, packet/byte counts, rates, delay, jitter, etc.)
- 2× Conv1d blocks (64 → 128 channels) with BatchNorm + ReLU + Dropout(0.2)
- Global average pooling
- FC head → 5 classes
- **~34K trainable parameters** (suitable for UAV deployment)

---

## Aggregation Strategies

| Strategy    | Description                                      | Byzantine Robust |
|-------------|--------------------------------------------------|-----------------|
| FedAvg      | Sample-weighted average (standard baseline)      | No              |
| FedProx     | FedAvg + proximal term (μ=0.01) for non-IID      | No              |
| FedMedian   | Coordinate-wise median across clients            | Up to 50%       |

---

## Key Results (Fast Mode — 5 rounds, 5 clients, α=0.5)

| Strategy   | Accuracy | Macro-F1 | Comm. Cost |
|------------|----------|----------|------------|
| FedAvg     | 37.3%    | 24.0%    | 6.47 MB    |
| FedProx    | 21.4%    | 7.0%     | 6.47 MB    |
| FedMedian  | 21.4%    | 7.0%     | 6.47 MB    |

*Full study (20 rounds, 10 clients) expected to reach 90%+ accuracy consistent with UAVIDS-2025 dataset properties.*

---

## NS-3 Simulation Parameters (matching UAVIDS-2025 generation)

| Parameter       | Value                        |
|-----------------|------------------------------|
| WiFi standard   | IEEE 802.11ac (5 GHz)        |
| Routing         | AODV                         |
| Channel model   | Nakagami-m (m=1, Rayleigh)   |
| Mobility        | RandomWaypoint 3D (BOID approx.) |
| Area            | 500×500×300 m                |
| UAV speed       | 7.5–22.5 m/s                 |
| Traffic         | UDP CBR (76 bytes, 1 pkt/s)  |
| Report interval | Every 5 seconds              |

---

## Citing

If you use this work, please cite:

```bibtex
@inproceedings{zeng2025uavids,
  title={UAVIDS-2025: A Benchmark Dataset for Intrusion Detection in UAV Networks},
  author={Zeng, Qingli and Bashir, Abdalrahman and Nait-Abdesselam, Farid},
  booktitle={2025 IEEE Conference on Communications and Network Security (CNS)},
  year={2025}, organization={IEEE}
}
```

---

## Target Venues

- IEEE Transactions on Mobile Computing
- IEEE Internet of Things Journal
- IEEE INFOCOM 2027
- IEEE Transactions on Information Forensics and Security
