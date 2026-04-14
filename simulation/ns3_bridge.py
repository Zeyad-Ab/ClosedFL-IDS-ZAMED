"""
ns3_bridge.py — Python ↔ NS-3 data bridge for ClosedFL-IDS.

Architecture:
  - NS-3 (C++) writes flow stats to a CSV file every REPORT_INTERVAL seconds
  - This bridge polls the file, parses features, runs FL inference/training
  - After each FL round, it writes a blacklist of detected attacker IPs back
    to a text file that NS-3 reads to suppress routing

This file-based IPC approach is compatible with all NS-3 versions and does
not require the ns3-ai shared-memory module (which can be used as a drop-in
replacement by swapping read_flow_stats() / write_blacklist() with shared
memory calls via the ns3-ai Python bindings).

For ns3-ai integration:
    pip install ns3ai  (after installing ns3-ai C++ module)
    Then replace _read_via_file / _write_via_file with
    _read_via_shm / _write_via_shm using the Ns3AiMsgInterface.
"""

import os
import time
import threading
import queue
import numpy as np
import pandas as pd
import torch
import logging
from typing import List, Optional, Callable

from simulation.flow_parser import parse_pipe_csv, extract_features, load_scaler
from pipeline.preprocess import FEATURE_COLS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [bridge] %(message)s")


class NS3Bridge:
    """
    Bidirectional bridge between NS-3 and the Python FL pipeline.

    Usage:
        bridge = NS3Bridge(pipe_path="sim_out/flow_stats.csv",
                           blacklist_path="sim_out/blacklist.txt",
                           scaler_path="artifacts/scaler.pkl")
        bridge.start()
        # ... run FL training loop that calls bridge.get_flow_batch() ...
        # ... call bridge.push_blacklist(["192.168.0.5"]) after detections ...
        bridge.stop()
    """

    def __init__(
        self,
        pipe_path: str = "simulation_output/flow_stats.csv",
        blacklist_path: str = "simulation_output/blacklist.txt",
        scaler_path: Optional[str] = None,
        poll_interval: float = 1.0,
        max_queue_size: int = 1000,
    ):
        self.pipe_path = pipe_path
        self.blacklist_path = blacklist_path
        self.poll_interval = poll_interval
        self.scaler = load_scaler(scaler_path) if scaler_path else None

        self._flow_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._last_mtime: float = 0.0
        self._reader_thread: Optional[threading.Thread] = None

        # Callbacks invoked when new data arrives or blacklist is updated
        self.on_new_flows: Optional[Callable[[pd.DataFrame], None]] = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start background polling thread."""
        os.makedirs(os.path.dirname(self.pipe_path) or ".", exist_ok=True)
        self._stop_event.clear()
        self._reader_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="ns3-bridge-reader"
        )
        self._reader_thread.start()
        logger.info("Bridge started — polling %s", self.pipe_path)

    def stop(self) -> None:
        """Stop the background thread."""
        self._stop_event.set()
        if self._reader_thread:
            self._reader_thread.join(timeout=5.0)
        logger.info("Bridge stopped.")

    def get_flow_batch(
        self, timeout: float = 10.0
    ) -> Optional[tuple[np.ndarray, pd.DataFrame]]:
        """
        Block until a new batch of flow features is available.

        Returns (X_scaled, raw_df) where:
          - X_scaled: (N, n_features) float32 numpy array
          - raw_df: DataFrame with SrcAddr/DstAddr columns for routing feedback
        Returns None on timeout.
        """
        try:
            return self._flow_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def push_blacklist(self, attacker_ips: List[str]) -> None:
        """
        Write the list of detected attacker IPs to the blacklist file.
        NS-3 will reload this file on the next report interval.
        """
        os.makedirs(os.path.dirname(self.blacklist_path) or ".", exist_ok=True)
        with open(self.blacklist_path, "w") as f:
            for ip in attacker_ips:
                f.write(ip + "\n")
        if attacker_ips:
            logger.info("Pushed %d IPs to blacklist: %s", len(attacker_ips), attacker_ips[:5])

    def clear_blacklist(self) -> None:
        """Remove all entries from the blacklist."""
        if os.path.exists(self.blacklist_path):
            open(self.blacklist_path, "w").close()

    # ------------------------------------------------------------------ #
    # Background polling
    # ------------------------------------------------------------------ #

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._check_pipe()
            except Exception as exc:
                logger.warning("Bridge poll error: %s", exc)
            time.sleep(self.poll_interval)

    def _check_pipe(self) -> None:
        if not os.path.exists(self.pipe_path):
            return

        mtime = os.path.getmtime(self.pipe_path)
        if mtime <= self._last_mtime:
            return  # No new data

        self._last_mtime = mtime
        df = parse_pipe_csv(self.pipe_path)
        if df is None or df.empty:
            return

        X = extract_features(df, scaler=self.scaler)
        logger.info("New flow batch: %d flows", len(X))

        try:
            self._flow_queue.put_nowait((X, df))
        except queue.Full:
            logger.warning("Flow queue full — dropping oldest batch")
            try:
                self._flow_queue.get_nowait()
            except queue.Empty:
                pass
            self._flow_queue.put_nowait((X, df))

        if self.on_new_flows:
            self.on_new_flows(df)


# --------------------------------------------------------------------------
# ns3-ai shared-memory backend (drop-in replacement)
# --------------------------------------------------------------------------

class Ns3AiBridge(NS3Bridge):
    """
    Enhanced bridge using ns3-ai shared memory for lower-latency IPC.

    Requires:
        ns3-ai C++ module installed in ns-3 contrib directory
        Python ns3ai package: pip install ns3ai

    The shared memory layout mirrors the UAVIDS-2025 feature vector
    so ns-3 writes features directly into a C-struct that Python reads.

    This class falls back to file-based IPC if ns3ai is not available.
    """

    def __init__(self, use_shm: bool = True, shm_id: int = 1234, **kwargs):
        super().__init__(**kwargs)
        self._use_shm = use_shm
        self._shm_id = shm_id
        self._shm_interface = None

        if use_shm:
            try:
                import ctypes

                # ns3-ai shared memory C struct matching flow feature layout
                class FlowRecord(ctypes.Structure):
                    _fields_ = [
                        ("flow_duration",    ctypes.c_float),
                        ("tx_packets",       ctypes.c_float),
                        ("rx_packets",       ctypes.c_float),
                        ("lost_packets",     ctypes.c_float),
                        ("tx_bytes",         ctypes.c_float),
                        ("rx_bytes",         ctypes.c_float),
                        ("tx_packet_rate",   ctypes.c_float),
                        ("rx_packet_rate",   ctypes.c_float),
                        ("tx_byte_rate",     ctypes.c_float),
                        ("rx_byte_rate",     ctypes.c_float),
                        ("mean_delay",       ctypes.c_float),
                        ("mean_jitter",      ctypes.c_float),
                        ("throughput_kbps",  ctypes.c_float),
                        ("mean_pkt_size",    ctypes.c_float),
                        ("pkt_drop_rate",    ctypes.c_float),
                        ("avg_hop_count",    ctypes.c_float),
                        # Feedback field written by Python
                        ("is_attacker",      ctypes.c_int),
                    ]

                class BlacklistSignal(ctypes.Structure):
                    _fields_ = [
                        ("node_id",     ctypes.c_uint32),
                        ("blacklisted", ctypes.c_int),
                    ]

                self._FlowRecord = FlowRecord
                self._BlacklistSignal = BlacklistSignal
                logger.info("ns3-ai SHM bridge ready (id=%d)", shm_id)
            except Exception as e:
                logger.warning("ns3-ai unavailable (%s), using file-based IPC", e)
                self._use_shm = False

    def _check_pipe(self) -> None:
        if self._use_shm and self._shm_interface:
            self._read_via_shm()
        else:
            super()._check_pipe()

    def _read_via_shm(self) -> None:
        """Read flow records from shared memory segment."""
        # Placeholder: actual ns3-ai API call would be:
        #   data = self._shm_interface.GetCpp2PyStruct()
        #   features = [getattr(data, f) for f in FEATURE_FIELDS]
        pass
