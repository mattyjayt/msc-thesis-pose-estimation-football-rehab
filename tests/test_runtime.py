import pytest

from rehab_motion.runtime import resolve_device


def test_auto_prefers_cuda_when_available() -> None:
    assert resolve_device("auto", cuda_available=True, mps_available=True) == "cuda"


def test_auto_uses_mps_on_supported_mac() -> None:
    assert resolve_device("auto", cuda_available=False, mps_available=True) == "mps"


def test_auto_falls_back_to_cpu() -> None:
    assert resolve_device("auto", cuda_available=False, mps_available=False) == "cpu"


def test_unavailable_requested_accelerator_fails_clearly() -> None:
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda", cuda_available=False, mps_available=True)
