"""Variable-length two-video datasets built from saved scaled angle arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def encode_angle_sequence(angles: np.ndarray) -> np.ndarray:
    """Replace NaN payloads by zero and retain their locations in validity channels."""

    values = np.asarray(angles, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Angle sequences must be two-dimensional")
    valid = np.isfinite(values)
    return np.concatenate([np.nan_to_num(values, nan=0.0), valid.astype(np.float32)], axis=1)


def load_scaled_sequences(
    data_root: Path,
    scaled_index: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Load usable frames once; no temporal resampling or missing-value interpolation."""

    sequences: dict[str, np.ndarray] = {}
    for row in scaled_index.to_dict(orient="records"):
        with np.load(data_root / row["scaled_path"]) as saved:
            angles = np.asarray(saved["angles"], dtype=np.float32)
        usable = np.isfinite(angles).any(axis=1)
        if usable.any():
            sequences[str(row["clip_id"])] = angles[usable]
    return sequences


class PairSimilarityDataset(Dataset):
    """Computed DTW pairs with targets and independent left/right sequence lengths."""

    def __init__(
        self,
        pairs: pd.DataFrame,
        sequences: dict[str, np.ndarray],
    ) -> None:
        self.pairs = pairs.reset_index(drop=True)
        self.samples = []
        for index, row in enumerate(self.pairs.to_dict(orient="records")):
            left = torch.from_numpy(encode_angle_sequence(sequences[row["clip_a"]]))
            right = torch.from_numpy(encode_angle_sequence(sequences[row["clip_b"]]))
            self.samples.append(
                (left, len(left), right, len(right), float(row["similarity"]), index)
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, int, torch.Tensor, int, float, int]:
        return self.samples[index]


def collate_similarity_pairs(
    batch: list[tuple[torch.Tensor, int, torch.Tensor, int, float, int]],
) -> tuple[torch.Tensor, ...]:
    """Pad each video independently while retaining pair and row identities."""

    left, left_lengths, right, right_lengths, targets, indices = zip(*batch, strict=True)
    return (
        pad_sequence(list(left), batch_first=True),
        torch.tensor(left_lengths, dtype=torch.long),
        pad_sequence(list(right), batch_first=True),
        torch.tensor(right_lengths, dtype=torch.long),
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(indices, dtype=torch.long),
    )
