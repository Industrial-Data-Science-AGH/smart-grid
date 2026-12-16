"""Optional PyTorch helpers for CPU, CUDA and Apple MPS training and inference."""

from contextlib import nullcontext
from pathlib import Path

import torch


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Prefer CUDA, then Apple MPS, then CPU. Explicit device selections take precedence."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device)


def load_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    device: str | torch.device = "auto",
    state_key: str | None = None,
    allow_pickle: bool = False,
) -> torch.nn.Module:
    """Load a state dict into a matching model, preserving its training/evaluation mode.

    Set state_key for a checkpoint containing multiple entries. Only enable allow_pickle
    for trusted legacy files containing objects such as NumPy arrays.
    """
    target = resolve_device(device)
    # Stage on CPU so saved CUDA device IDs never matter and optimizer data stays off the GPU.
    state = torch.load(path, map_location="cpu", weights_only=not allow_pickle)
    if state_key is not None:
        state = state[state_key]
    model.load_state_dict(state)
    return model.to(target)


def bf16_autocast(device: str | torch.device, *, enabled: bool = True):
    """Use mixed precision only on CUDA devices with native BF16 support."""
    target = resolve_device(device)
    if not enabled or target.type != "cuda":
        return nullcontext()
    with torch.cuda.device(target):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)
