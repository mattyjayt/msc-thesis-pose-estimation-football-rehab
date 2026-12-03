import pytest
import torch

from rehab_motion.models import Conv1DGRU, TemporalConvolutionalNetwork


@pytest.mark.parametrize("model_class", [Conv1DGRU, TemporalConvolutionalNetwork])
def test_temporal_model_output_and_backward(model_class: type[torch.nn.Module]) -> None:
    model = model_class(input_channels=5, channels=8, dropout=0.0)
    values = torch.randn(2, 6, 5)
    lengths = torch.tensor([6, 4])

    logits = model(values, lengths)
    assert logits.shape == (2,)
    logits.mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("model_class", [Conv1DGRU, TemporalConvolutionalNetwork])
def test_padding_does_not_change_sequence_prediction(model_class: type[torch.nn.Module]) -> None:
    torch.manual_seed(42)
    model = model_class(input_channels=3, channels=8, dropout=0.0).eval()
    values = torch.randn(1, 5, 3)
    lengths = torch.tensor([5])
    padded = torch.cat([values, torch.full((1, 4, 3), 100.0)], dim=1)

    with torch.no_grad():
        original = model(values, lengths)
        padded_output = model(padded, lengths)
    torch.testing.assert_close(original, padded_output, rtol=1e-5, atol=1e-5)
