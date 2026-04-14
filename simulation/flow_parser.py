"""
flow_parser.py — Convert NS-3 FlowMonitor XML or live CSV pipe
                 into UAVIDS-2025 feature format.

The live CSV pipe (flow_stats.csv) is written by fanet_sim.cc
every FLOW_REPORT_INTERVAL seconds. This module:
  1. Reads the pipe file
  2. Drops IP/port meta-columns used only for routing feedback
  3. Applies the pre-fitted StandardScaler
  4. Returns a numpy array ready for model inference
"""

import os
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import pickle
from typing import Optional

from pipeline.preprocess import FEATURE_COLS


def parse_pipe_csv(pipe_path: str, scaler_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Read the live flow_stats.csv pipe written by NS-3.

    Returns a DataFrame with UAVIDS-2025 feature columns (unscaled),
    plus SrcAddr/DstAddr kept for routing feedback identification.
    Returns None if the file is empty or missing.
    """
    if not os.path.exists(pipe_path):
        return None

    try:
        df = pd.read_csv(pipe_path)
    except pd.errors.EmptyDataError:
        return None

    if df.empty:
        return None

    # Clip extreme values
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    return df


def extract_features(df: pd.DataFrame, scaler=None) -> np.ndarray:
    """
    Extract and scale feature matrix from a parsed flow DataFrame.
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        for c in missing:
            df[c] = 0.0  # pad missing columns with zero

    X = df[FEATURE_COLS].values.astype(np.float32)

    if scaler is not None:
        X = scaler.transform(X)

    return X


def parse_flowmonitor_xml(xml_path: str) -> pd.DataFrame:
    """
    Parse the final FlowMonitor XML file written at simulation end.
    Returns a DataFrame with all UAVIDS-2025 features.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    records = []
    flow_stats = root.find("FlowStats")
    ipv4_classifier = root.find("Ipv4FlowClassifier")

    # Build fid → (src, sport, dst, dport, proto) map
    flow_map = {}
    if ipv4_classifier is not None:
        for flow in ipv4_classifier.findall("Flow"):
            fid = int(flow.get("flowId"))
            flow_map[fid] = {
                "SrcAddr": flow.get("sourceAddress", ""),
                "SrcPort": int(flow.get("sourcePort", 0)),
                "DstAddr": flow.get("destinationAddress", ""),
                "DstPort": int(flow.get("destinationPort", 0)),
                "Protocol": int(flow.get("protocol", 17)),
            }

    if flow_stats is None:
        return pd.DataFrame()

    for flow in flow_stats.findall("Flow"):
        fid = int(flow.get("flowId"))
        tx_packets = int(flow.get("txPackets", 0))
        rx_packets = int(flow.get("rxPackets", 0))
        lost = int(flow.get("lostPackets", 0))
        tx_bytes = int(flow.get("txBytes", 0))
        rx_bytes = int(flow.get("rxBytes", 0))
        delay_sum = float(flow.get("delaySum", "0ns").replace("ns", "")) * 1e-9
        jitter_sum = float(flow.get("jitterSum", "0ns").replace("ns", "")) * 1e-9

        # Parse timestamps
        t_first = flow.get("timeFirstTxPacket", "+0ns")
        t_last = flow.get("timeLastRxPacket", "+0ns")

        def ns_to_s(ts: str) -> float:
            ts = ts.lstrip("+").replace("ns", "")
            return float(ts) * 1e-9 if ts else 0.0

        duration = max(ns_to_s(t_last) - ns_to_s(t_first), 1e-6)

        tx_rate = tx_packets / duration
        rx_rate = rx_packets / duration
        tx_byte_rate = tx_bytes / duration
        rx_byte_rate = rx_bytes / duration
        mean_delay = delay_sum / max(rx_packets, 1)
        mean_jitter = jitter_sum / max(rx_packets - 1, 1)
        throughput_kbps = (rx_byte_rate * 8) / 1000.0
        mean_pkt_size = tx_bytes / max(tx_packets, 1)
        drop_rate = lost / max(tx_packets, 1)

        rec = {
            "FlowID": fid,
            "FlowDuration/s": duration,
            "TxPackets": tx_packets,
            "RxPackets": rx_packets,
            "LostPackets": lost,
            "TxBytes": tx_bytes,
            "RxBytes": rx_bytes,
            "TxPacketRate/s": tx_rate,
            "RxPacketRate/s": rx_rate,
            "TxByteRate/s": tx_byte_rate,
            "RxByteRate/s": rx_byte_rate,
            "MeanDelay/s": mean_delay,
            "MeanJitter/s": mean_jitter,
            "Throughput/Kbps": throughput_kbps,
            "MeanPacketSize": mean_pkt_size,
            "PacketDropRate": drop_rate,
            "AverageHopCount": 1.0,
        }
        if fid in flow_map:
            rec.update(flow_map[fid])

        records.append(rec)

    return pd.DataFrame(records)


def load_scaler(path: str):
    """Load a pre-fitted scaler from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)
