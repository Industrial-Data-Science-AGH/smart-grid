import pickle
from importlib import import_module

import numpy as np
import pytest

torch = pytest.importorskip("torch")
device = import_module("core.device")


def test_auto_selection_and_cpu_override(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert device.resolve_device().type == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert device.resolve_device().type == "mps"
    assert device.resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert device.resolve_device().type == "cuda"
    assert device.resolve_device("mps").type == "mps"
    assert device.resolve_device("cuda:1").index == 1


def test_cpu_inference(tmp_path):
    source = torch.nn.Linear(4, 2)
    path = tmp_path / "weights.pt"
    torch.save(source.state_dict(), path)
    model = device.load_checkpoint(torch.nn.Linear(4, 2).eval(), path, device="cpu")
    assert not model.training
    inputs = torch.ones(1, 4)
    with device.bf16_autocast("cpu"):
        torch.testing.assert_close(model(inputs), source(inputs))


def test_legacy_checkpoint_requires_explicit_opt_in(tmp_path):
    source = torch.nn.Linear(4, 2)
    path = tmp_path / "agent.pt"
    torch.save({"agent_state_dict": source.state_dict(), "rms_mean": np.zeros(4)}, path)
    model = torch.nn.Linear(4, 2)
    with pytest.raises(pickle.UnpicklingError):
        device.load_checkpoint(model, path, state_key="agent_state_dict")
    device.load_checkpoint(
        model, path, device="cpu", state_key="agent_state_dict", allow_pickle=True
    )
    torch.testing.assert_close(model.state_dict(), source.state_dict())


@pytest.mark.parametrize("backend", ["cuda", "mps"])
def test_cpu_to_gpu_and_back(tmp_path, backend):
    available = (
        torch.cuda.is_available() if backend == "cuda" else torch.backends.mps.is_available()
    )
    if not available:
        pytest.skip(f"requires {backend}")
    source = torch.nn.Linear(4, 2)
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": source.state_dict()}, path)
    model = device.load_checkpoint(torch.nn.Linear(4, 2), path, state_key="model_state_dict")
    assert model.weight.device.type == backend

    inputs = torch.ones(1, 4, device=backend)
    with device.bf16_autocast(model.weight.device, enabled=False):
        torch.testing.assert_close(model(inputs).cpu(), source(inputs.cpu()))
    with device.bf16_autocast(model.weight.device):
        output = model(inputs)
    native = backend == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    assert output.dtype == (torch.bfloat16 if native else torch.float32)

    torch.save(model.state_dict(), path)
    restored = device.load_checkpoint(torch.nn.Linear(4, 2), path, device="cpu")
    torch.testing.assert_close(restored.state_dict(), source.state_dict())
