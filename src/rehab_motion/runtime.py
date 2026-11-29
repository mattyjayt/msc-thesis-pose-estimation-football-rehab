"""Consistent accelerator selection for local and CUDA experiments."""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from typing import Literal

Device = Literal["cpu", "mps", "cuda"]
RequestedDevice = Literal["auto", "cpu", "mps", "cuda"]


@dataclass(frozen=True)
class RuntimeInfo:
    python: str
    platform: str
    torch: str
    requested_device: str
    selected_device: Device


def resolve_device(
    requested: RequestedDevice,
    *,
    cuda_available: bool,
    mps_available: bool,
) -> Device:
    """Resolve auto to CUDA > MPS > CPU, failing clearly on unavailable explicit requests."""

    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if requested == "mps" and not mps_available:
        raise RuntimeError("MPS was requested but the PyTorch MPS backend is unavailable")
    if requested != "auto":
        return requested
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"


def inspect_runtime(requested: RequestedDevice = "auto") -> dict[str, str]:
    """Return actual, not assumed, runtime capabilities."""

    import torch

    mps_backend = getattr(torch.backends, "mps", None)
    info = RuntimeInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        requested_device=requested,
        selected_device=resolve_device(
            requested,
            cuda_available=torch.cuda.is_available(),
            mps_available=bool(mps_backend and mps_backend.is_available()),
        ),
    )
    return asdict(info)
