"""
1D-CNN and LSTM intrusion detection models for UAVIDS-2025.

1D-CNN Architecture:
  - Input: (batch, n_features) → reshaped to (batch, 1, n_features)
  - Two Conv1d blocks (BatchNorm + ReLU + Dropout)
  - Global average pooling
  - FC head → n_classes
  ~34K parameters — deployable on Raspberry Pi / UAV onboard compute

LSTM Architecture:
  - Input: (batch, n_features) → each feature treated as a timestep
  - Bidirectional LSTM (hidden=64, layers=2)
  - Last hidden state → FC → n_classes
  ~130K parameters — suited for temporal flow pattern detection
"""

import torch
import torch.nn as nn
from typing import List


# --------------------------------------------------------------------------
# 1D-CNN (existing, original model)
# --------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IDSModel(nn.Module):
    """Lightweight 1D-CNN for network flow classification."""

    def __init__(
        self,
        n_features: int = 16,
        n_classes: int = 5,
        hidden_channels: List[int] = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = [64, 128]

        layers = []
        in_ch = 1
        for out_ch in hidden_channels:
            layers.append(ConvBlock(in_ch, out_ch, kernel=3, dropout=dropout))
            in_ch = out_ch

        self.conv_layers = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(in_ch, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)             # (B, 1, n_features)
        x = self.conv_layers(x)            # (B, C, n_features)
        x = self.gap(x).squeeze(-1)        # (B, C)
        return self.classifier(x)          # (B, n_classes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ---- FedPer support -----------------------------------------------
    # The model is logically split into:
    #   shared body : conv_layers + gap  (indices 0..N_SHARED_KEYS-1 in state_dict)
    #   personal head: classifier         (remaining keys)
    # These counts are used by get_shared_parameters / get_personal_parameters.

    @property
    def _shared_keys(self) -> List[str]:
        return [k for k in self.state_dict() if k.startswith("conv_layers")]

    @property
    def _personal_keys(self) -> List[str]:
        return [k for k in self.state_dict() if k.startswith("classifier")]


# --------------------------------------------------------------------------
# LSTM model (new)
# --------------------------------------------------------------------------

class LSTMIDSModel(nn.Module):
    """
    Bidirectional LSTM for temporal network flow classification.

    Treats each of the 16 features as a timestep in a 1-D sequence.
    Bidirectional LSTM captures both forward and backward feature interactions.
    """

    def __init__(
        self,
        n_features: int = 16,
        n_classes: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=1,          # each feature is a scalar timestep
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

        # Bidirectional → 2 * hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features) → (B, n_features, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        out, (hn, _) = self.lstm(x)
        # Concatenate last hidden state from both directions
        # hn shape: (num_layers * 2, B, hidden_size)
        fwd = hn[-2]   # last forward layer
        bwd = hn[-1]   # last backward layer
        combined = torch.cat([fwd, bwd], dim=1)   # (B, hidden_size * 2)
        return self.classifier(self.dropout(combined))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def _shared_keys(self) -> List[str]:
        return [k for k in self.state_dict() if k.startswith("lstm")]

    @property
    def _personal_keys(self) -> List[str]:
        return [k for k in self.state_dict() if k.startswith("classifier")]


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

def get_model(
    n_features: int = 16,
    n_classes: int = 5,
    model_type: str = "cnn",
) -> nn.Module:
    """
    Create an IDS model.

    Args:
        n_features: number of input features (16 for UAVIDS-2025)
        n_classes:  number of output classes (5)
        model_type: "cnn" (default) or "lstm"
    """
    if model_type == "lstm":
        model = LSTMIDSModel(n_features=n_features, n_classes=n_classes)
    else:
        model = IDSModel(n_features=n_features, n_classes=n_classes)

    print(f"[model] {model.__class__.__name__} ({model_type.upper()}) — "
          f"{model.count_parameters():,} trainable parameters")
    return model


def get_parameters(model: nn.Module) -> list:
    """Return model state dict values as a list of numpy arrays."""
    return [val.cpu().numpy() for val in model.state_dict().values()]


def get_shared_parameters(model: nn.Module) -> list:
    """Return only the shared (body) parameters for FedPer aggregation."""
    sd = model.state_dict()
    shared_keys = model._shared_keys
    return [sd[k].cpu().numpy() for k in shared_keys]


def get_personal_parameters(model: nn.Module) -> list:
    """Return only the personal (head) parameters — not aggregated in FedPer."""
    sd = model.state_dict()
    personal_keys = model._personal_keys
    return [sd[k].cpu().numpy() for k in personal_keys]


def set_shared_parameters(model: nn.Module, parameters: list) -> None:
    """Load only the shared parameters into the model (FedPer server→client)."""
    sd = model.state_dict()
    for k, v in zip(model._shared_keys, parameters):
        sd[k] = torch.tensor(v)
    model.load_state_dict(sd, strict=True)


if __name__ == "__main__":
    for mtype in ["cnn", "lstm"]:
        m = get_model(model_type=mtype)
        dummy = torch.randn(4, 16)
        out = m(dummy)
        print(f"  {mtype.upper()} output shape: {out.shape}")
        print(f"  Shared keys:   {len(m._shared_keys)}")
        print(f"  Personal keys: {len(m._personal_keys)}")
