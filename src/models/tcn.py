"""Temporal Convolutional Network (TCN) for sumo bout prediction.

Replaces RNN with dilated causal convolutions. TCNs parallelize better,
have explicit control over receptive field, and often match or beat RNNs
on sequence tasks.

Architecture: Siamese TCN processes each rikishi's bout history,
then combines with matchup features for prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class _TemporalBlock(nn.Module):
    """Single TCN block: two causal dilated convolutions with residual connection."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = weight_norm(nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            padding=padding, dilation=dilation,
        ))
        self.conv2 = weight_norm(nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            padding=padding, dilation=dilation,
        ))
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.padding = padding

        # Residual connection (1x1 conv if channels change)
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, seq_len)"""
        out = self.conv1(x)
        # Causal: trim future values
        out = out[:, :, :x.size(2)]
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = out[:, :, :x.size(2)]
        out = self.relu(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class SumoTCN(nn.Module):
    """Siamese TCN for bout sequence prediction.

    Each rikishi's bout history is processed by a shared-weight TCN,
    then the final representations are combined with matchup features.

    Args:
        input_dim: per-step feature dimension (default 16).
        hidden_dim: number of channels in TCN layers.
        matchup_dim: dimension of matchup feature vector.
        num_layers: number of TCN blocks (receptive field grows exponentially).
        kernel_size: convolution kernel size.
        dropout: dropout rate.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 64,
        matchup_dim: int = 9,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()

        layers = []
        for i in range(num_layers):
            in_ch = input_dim if i == 0 else hidden_dim
            dilation = 2 ** i
            layers.append(_TemporalBlock(
                in_ch, hidden_dim, kernel_size, dilation, dropout,
            ))
        self.tcn = nn.Sequential(*layers)

        # Attention pooling over temporal outputs
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

        fc_input = hidden_dim * 2 + matchup_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward_one(self, seq: torch.Tensor) -> torch.Tensor:
        """Process one rikishi's sequence.

        Args:
            seq: (batch, seq_len, input_dim)
        Returns:
            context: (batch, hidden_dim)
        """
        # TCN expects (batch, channels, seq_len)
        x = seq.transpose(1, 2)
        x = self.tcn(x)  # (batch, hidden_dim, seq_len)
        x = x.transpose(1, 2)  # (batch, seq_len, hidden_dim)

        # Attention pooling (mask zero-padded steps)
        mask = (seq.abs().sum(dim=-1) > 0).float()  # (batch, seq_len)
        scores = self.attn(x).squeeze(-1)  # (batch, seq_len)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = (x * weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden_dim)
        return context

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        matchup: torch.Tensor,
    ) -> torch.Tensor:
        h_a = self.forward_one(seq_a)
        h_b = self.forward_one(seq_b)
        combined = torch.cat([h_a, h_b, matchup], dim=1)
        return torch.sigmoid(self.fc(combined)).squeeze(-1)
