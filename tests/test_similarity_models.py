import numpy as np
import pytest
import torch

from rehab_motion.similarity_data import collate_similarity_pairs, encode_angle_sequence
from rehab_motion.similarity_models import SymmetricSimilarityNetwork


@pytest.mark.parametrize("architecture", ["gru", "tcn"])
def test_similarity_network_is_symmetric_and_padding_invariant(architecture: str) -> None:
    torch.manual_seed(7)
    model = SymmetricSimilarityNetwork(
        architecture=architecture,
        angle_channels=2,
        channels=8,
        dropout=0.0,
    ).eval()
    left = torch.tensor(
        [[[1.0, 0.0, 1.0, 1.0], [0.5, 0.2, 1.0, 1.0], [-0.2, 0.4, 1.0, 1.0]]]
    )
    right = torch.tensor([[[0.2, 0.4, 1.0, 1.0], [0.1, 0.3, 1.0, 1.0]]])
    lengths_a = torch.tensor([3])
    lengths_b = torch.tensor([2])
    with torch.no_grad():
        forward = model(left, lengths_a, right, lengths_b)
        reverse = model(right, lengths_b, left, lengths_a)
        padded = model(
            torch.cat([left, torch.full((1, 4, 4), 99.0)], dim=1),
            lengths_a,
            right,
            lengths_b,
        )
    assert forward.shape == (1,)
    assert 0 < forward.item() < 1
    assert torch.allclose(forward, reverse, atol=1e-6)
    assert torch.allclose(forward, padded, atol=1e-6)


def test_angle_encoding_preserves_validity_and_neutralizes_missing_values() -> None:
    encoded = encode_angle_sequence(np.asarray([[1.0, np.nan], [np.nan, 2.0]]))
    assert encoded.shape == (2, 4)
    assert np.isfinite(encoded).all()
    assert np.allclose(encoded[:, :2], [[1.0, 0.0], [0.0, 2.0]])
    assert np.allclose(encoded[:, 2:], [[1.0, 0.0], [0.0, 1.0]])


def test_pair_collation_tracks_independent_lengths() -> None:
    batch = [
        (torch.ones(3, 4), 3, torch.ones(2, 4), 2, 0.7, 4),
        (torch.ones(1, 4), 1, torch.ones(4, 4), 4, 0.2, 9),
    ]
    left, left_lengths, right, right_lengths, targets, indices = collate_similarity_pairs(
        batch
    )
    assert left.shape == (2, 3, 4)
    assert right.shape == (2, 4, 4)
    assert left_lengths.tolist() == [3, 1]
    assert right_lengths.tolist() == [2, 4]
    assert targets.tolist() == pytest.approx([0.7, 0.2])
    assert indices.tolist() == [4, 9]
