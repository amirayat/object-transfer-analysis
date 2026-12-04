"""Causal dilated TCN for learned person-object holding probabilities.

The network maps a (N_FEATURES, T) feature sequence to a per-frame logit.
Every convolution is left-padded only, so the output at frame t depends on
frames <= t. Checkpoints store the feature schema; loading fails when it does
not match the current extractor.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from temporal_features import FEATURE_NAMES, FEATURE_VERSION, N_FEATURES

CHECKPOINT_FORMAT = "possession-tcn-v1"


class PossessionCheckpointError(RuntimeError):
    """Raised when a TCN checkpoint is missing or incompatible."""


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Conv1d(in_channels, out_channels, 1)
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        y = self.dropout(F.relu(self.conv1(x)))
        y = self.dropout(F.relu(self.conv2(y)))
        return F.relu(y + self.residual(x))


class PossessionTCN(nn.Module):
    def __init__(self, n_features=N_FEATURES, channels=32, kernel_size=3,
                 dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        self.config = {"channels": channels, "kernel_size": kernel_size,
                       "dilations": list(dilations), "dropout": dropout}
        blocks, in_channels = [], n_features
        for dilation in dilations:
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation, dropout))
            in_channels = channels
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Conv1d(channels, 1, 1)

    def receptive_field_frames(self):
        k = self.config["kernel_size"]
        return 1 + 2 * (k - 1) * sum(self.config["dilations"])

    def forward(self, x):
        """x: (batch, N_FEATURES, T) -> logits (batch, T)."""
        return self.head(self.blocks(x)).squeeze(1)


def save_checkpoint(path, model, training_meta=None):
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "state_dict": model.state_dict(),
        "model_config": model.config,
        "feature_names": list(FEATURE_NAMES),
        "feature_version": FEATURE_VERSION,
        "training": training_meta or {},
    }, Path(path))


def load_checkpoint(path):
    """Load a compatible checkpoint; raise PossessionCheckpointError otherwise."""
    path = Path(path)
    if not path.is_file():
        raise PossessionCheckpointError(f"TCN checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise PossessionCheckpointError(f"Not a possession TCN checkpoint: {path}")
    if payload.get("feature_version") != FEATURE_VERSION:
        raise PossessionCheckpointError(
            f"Feature version {payload.get('feature_version')!r} != {FEATURE_VERSION!r}")
    if list(payload.get("feature_names", [])) != list(FEATURE_NAMES):
        raise PossessionCheckpointError("Checkpoint feature schema does not match the extractor")
    cfg = payload["model_config"]
    model = PossessionTCN(n_features=N_FEATURES, channels=cfg["channels"],
                          kernel_size=cfg["kernel_size"], dilations=tuple(cfg["dilations"]),
                          dropout=cfg["dropout"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("training", {})


@torch.no_grad()
def predict_pair_probabilities(model, sequences):
    """Return {pair: float32 array (T,)} of holding probabilities, one sequence at a time."""
    model.eval()
    out = {}
    for pair, seq in sequences.items():
        x = torch.from_numpy(np.ascontiguousarray(seq.T[None]))
        out[pair] = torch.sigmoid(model(x))[0].numpy().astype(np.float32)
    return out
