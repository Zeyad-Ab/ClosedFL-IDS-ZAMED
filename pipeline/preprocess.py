"""
Preprocessing pipeline for UAVIDS-2025 dataset.

Handles:
- Loading and cleaning raw CSV
- Dropping non-feature columns (FlowID, IPs, ports)
- Label encoding
- Standard scaling
- Train/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import os

LABEL_COL = "label"
DROP_COLS = ["FlowID", "SrcAddr", "SrcPort", "DstAddr", "DstPort", "Protocol"]

FEATURE_COLS = [
    "FlowDuration/s",
    "TxPackets",
    "RxPackets",
    "LostPackets",
    "TxBytes",
    "RxBytes",
    "TxPacketRate/s",
    "RxPacketRate/s",
    "TxByteRate/s",
    "RxByteRate/s",
    "MeanDelay/s",
    "MeanJitter/s",
    "Throughput/Kbps",
    "MeanPacketSize",
    "PacketDropRate",
    "AverageHopCount",
]

# Alphabetical order matches what LabelEncoder.fit() produces
CLASS_NAMES = [
    "Blackhole Attack",   # 0
    "Flooding Attack",    # 1
    "Normal Traffic",     # 2
    "Sybil Attack",       # 3
    "Wormhole Attack",    # 4
]

NORMAL_CLASS_IDX = 2   # index of "Normal Traffic" in CLASS_NAMES
ATTACK_CLASS_IDXS = [0, 1, 3, 4]  # all non-normal classes


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load CSV, drop duplicates, fix obvious anomalies."""
    df = pd.read_csv(csv_path)
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL])
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"[preprocess] Removed {before - after} duplicate/null rows ({before} → {after})")

    # Clip extreme outliers at 99.9th percentile per numeric feature to reduce skew
    for col in FEATURE_COLS:
        cap = df[col].quantile(0.999)
        df[col] = df[col].clip(upper=cap)

    return df


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    le = LabelEncoder()
    le.fit(CLASS_NAMES)
    df = df.copy()
    df[LABEL_COL] = le.transform(df[LABEL_COL])
    return df, le


def scale_features(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, scaler


def preprocess(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
    artifacts_dir: str | None = None,
) -> dict:
    """
    Full preprocessing pipeline. Returns a dict with:
        X_train, X_test, y_train, y_test (numpy arrays)
        scaler, label_encoder
        feature_cols, class_names
    """
    df = load_and_clean(csv_path)
    df, le = encode_labels(df)

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[LABEL_COL].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_test, scaler = scale_features(X_train, X_test)

    print(f"[preprocess] Train: {len(X_train):,}  Test: {len(X_test):,}")
    print(f"[preprocess] Features: {len(FEATURE_COLS)}  Classes: {len(CLASS_NAMES)}")

    unique, counts = np.unique(y_train, return_counts=True)
    for cls_idx, cnt in zip(unique, counts):
        print(f"  {le.classes_[cls_idx]:20s}: {cnt:6,} train samples")

    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
        with open(os.path.join(artifacts_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        with open(os.path.join(artifacts_dir, "label_encoder.pkl"), "wb") as f:
            pickle.dump(le, f)
        print(f"[preprocess] Saved scaler and label encoder to {artifacts_dir}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "label_encoder": le,
        "feature_cols": FEATURE_COLS,
        "class_names": list(le.classes_),
    }


if __name__ == "__main__":
    import sys

    csv = sys.argv[1] if len(sys.argv) > 1 else "data/UAVIDS-2025.csv"
    result = preprocess(csv, artifacts_dir="artifacts")
    print("Preprocessing complete.")
