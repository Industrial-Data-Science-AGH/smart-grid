from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .agents import Agent, DoNothingAgent

if TYPE_CHECKING:
    from grid2op.Environment import BaseEnv


def load_agent(spec: str) -> Callable[[BaseEnv], Agent]:
    """Load a built-in agent or a factory from path/to/agent.py:make_agent."""

    if spec == "do-nothing":
        return lambda env: DoNothingAgent(env.action_space)

    path_str, separator, factory_name = spec.rpartition(":")

    if not separator or not path_str or not factory_name:
        raise ValueError("Expected 'do-nothing' or 'path/to/agent.py:make_agent'")

    path = Path(path_str).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Agent file not found: {path}")

    module_name = f"_benchmark_agent_{path.stem}_{abs(hash(path))}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)

    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Cannot load agent module from {path}")

    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module

    try:
        module_spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise

    factory = getattr(module, factory_name, None)

    if not callable(factory):
        raise ValueError(f"Agent factory '{factory_name}' not found or not callable")

    return factory
