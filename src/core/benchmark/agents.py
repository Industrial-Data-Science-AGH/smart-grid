from __future__ import annotations

from time import perf_counter_ns
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from grid2op.Action import ActionSpace, BaseAction
    from grid2op.Observation import BaseObservation


class Agent(Protocol):
    """Common interface for benchmark agents."""

    def act(self, observation: BaseObservation) -> BaseAction:
        ...

class DoNothingAgent:
    """Baseline agent that always returns a no-op action."""

    def __init__(self, action_space: ActionSpace) -> None:
        self.action_space = action_space

    def act(self, observation: BaseObservation) -> BaseAction:
        return self.action_space({})

def timed_act(
    agent: Agent,
    observation: BaseObservation,
) -> tuple[BaseAction, float]:
    """Return the chosen action and decision latency in milliseconds."""
    start = perf_counter_ns()
    action = agent.act(observation)
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000

    return action, elapsed_ms