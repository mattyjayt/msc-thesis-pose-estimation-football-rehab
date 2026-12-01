"""Small temporal neural networks with explicit variable-length handling."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class Conv1DGRU(nn.Module):
    """Local convolutional smoothing followed by a packed GRU summary."""

    def __init__(self, input_channels: int, channels: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(input_channels, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(channels, channels, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, 1))

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(values.shape[1], device=values.device)
        mask = positions.unsqueeze(0) < lengths.to(values.device).unsqueeze(1)
        convolved = self.convolution(
            (values * mask.unsqueeze(2)).transpose(1, 2)
        ).transpose(1, 2)
        convolved = convolved * mask.unsqueeze(2)
        packed = pack_padded_sequence(
            convolved,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(-1)


class TemporalResidualBlock(nn.Module):
    """Dilated same-length convolutions with a residual connection."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = dilation * 2 // 2
        self.convolution1 = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.convolution2 = nn.Conv1d(
            output_channels,
            output_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.convolution1(values)
        hidden = self.dropout(self.activation(hidden)) * mask.unsqueeze(1)
        hidden = self.dropout(self.activation(self.convolution2(hidden)))
        output = hidden + self.residual(values)
        return output * mask.unsqueeze(1)


class TemporalConvolutionalNetwork(nn.Module):
    """Four dilated residual blocks with masked temporal pooling."""

    def __init__(self, input_channels: int, channels: int = 64, dropout: float = 0.2) -> None:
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
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * channels, 1))

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(values.shape[1], device=values.device)
        mask = positions.unsqueeze(0) < lengths.to(values.device).unsqueeze(1)
        hidden = values.transpose(1, 2) * mask.unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden, mask)
        masked = hidden * mask.unsqueeze(1)
        mean = masked.sum(dim=2) / lengths.to(values.device).clamp(min=1).unsqueeze(1)
        maximum = hidden.masked_fill(~mask.unsqueeze(1), -1e4).max(dim=2).values
        return self.head(torch.cat([mean, maximum], dim=1)).squeeze(-1)
