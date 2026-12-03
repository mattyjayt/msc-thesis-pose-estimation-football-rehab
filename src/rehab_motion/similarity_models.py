"""Shared-weight temporal encoders with explicitly symmetric pair heads."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from rehab_motion.models import TemporalResidualBlock


class GRUEncoder(nn.Module):
    """Convolution-smoothed packed GRU with a single sequence embedding."""

    def __init__(self, input_channels: int, channels: int, dropout: float) -> None:
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(input_channels, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(channels, channels, batch_first=True)

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(values.shape[1], device=values.device)
        mask = positions.unsqueeze(0) < lengths.to(values.device).unsqueeze(1)
        hidden = self.convolution(
            (values * mask.unsqueeze(2)).transpose(1, 2)
        ).transpose(1, 2)
        packed = pack_padded_sequence(
            hidden * mask.unsqueeze(2),
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, final_hidden = self.gru(packed)
        return final_hidden[-1]


class TCNEncoder(nn.Module):
    """Dilated residual encoder with masked mean/max temporal pooling."""

    def __init__(self, input_channels: int, channels: int, dropout: float) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TemporalResidualBlock(
                    input_channels if dilation == 1 else channels,
                    channels,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in (1, 2, 4, 8)
            ]
        )

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(values.shape[1], device=values.device)
        mask = positions.unsqueeze(0) < lengths.to(values.device).unsqueeze(1)
        hidden = values.transpose(1, 2) * mask.unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden, mask)
        masked = hidden * mask.unsqueeze(1)
        mean = masked.sum(dim=2) / lengths.to(values.device).clamp(min=1).unsqueeze(1)
        maximum = hidden.masked_fill(~mask.unsqueeze(1), -1e4).max(dim=2).values
        return torch.cat([mean, maximum], dim=1)


class SymmetricSimilarityNetwork(nn.Module):
    """Encode both clips with one network and score order-invariant pair features."""

    def __init__(
        self,
        *,
        architecture: str,
        angle_channels: int,
        channels: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if architecture not in {"gru", "tcn"}:
            raise ValueError(f"Unknown similarity architecture: {architecture}")
        self.architecture = architecture
        self.angle_channels = angle_channels
        input_channels = 2 * angle_channels
        self.encoder: nn.Module
        if architecture == "gru":
            self.encoder = GRUEncoder(input_channels, channels, dropout)
            embedding_channels = channels
        else:
            self.encoder = TCNEncoder(input_channels, channels, dropout)
            embedding_channels = 2 * channels
        self.head = nn.Sequential(
            nn.Linear(2 * embedding_channels, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(
        self,
        left: torch.Tensor,
        left_lengths: torch.Tensor,
        right: torch.Tensor,
        right_lengths: torch.Tensor,
    ) -> torch.Tensor:
        left_embedding = self.encoder(left, left_lengths)
        right_embedding = self.encoder(right, right_lengths)
        pair = torch.cat(
            [
                torch.abs(left_embedding - right_embedding),
                left_embedding * right_embedding,
            ],
            dim=1,
        )
        return torch.sigmoid(self.head(pair).squeeze(-1))
