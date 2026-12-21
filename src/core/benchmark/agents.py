from __future__ import annotations

from time import perf_counter_ns
from typing import TYPE_CHECKING, Protocol
from collections.abc import Callable

import numpy as np

from .env import DEFAULT_OBS_ATTRS, load_bus14_actions

if TYPE_CHECKING:
    from grid2op.Action import ActionSpace, BaseAction
    from grid2op.Observation import ObservationSpace, BaseObservation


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

class PolicyAgent:
    """Wrap a policy that maps flat observations to discrete action indices."""

    def __init__(
        self,
        policy: Callable[[np.ndarray], int],
        observation_space: ObservationSpace,
        action_space: ActionSpace,
        n_actions: int = 50,
        obs_attrs: tuple[str, ...] = DEFAULT_OBS_ATTRS,
        obs_mean: np.ndarray | None = None,
        obs_var: np.ndarray | None = None,
        idle_threshold: float | None = None,
    ) -> None:
        from grid2op.gym_compat import BoxGymObsSpace, DiscreteActSpace

        self.policy = policy

        self.obs_converter = BoxGymObsSpace(
            observation_space,
            attr_to_keep=obs_attrs,
        )

        self.act_converter = DiscreteActSpace(
            action_space,
            action_list=load_bus14_actions(n_actions),
        )

        if (obs_mean is None) != (obs_var is None):
            raise ValueError("obs_mean and obs_var must be provided together")

        if obs_mean is not None and obs_var is not None:
            expected_shape = self.obs_converter.shape

            if obs_mean.shape != expected_shape or obs_var.shape != expected_shape:
                raise ValueError("Normalization statistics must match observation shape")

            if not np.isfinite(obs_mean).all() or not np.isfinite(obs_var).all():
                raise ValueError("Normalization statistics must be finite")

            if np.any(obs_var < 0):
                raise ValueError("Observation variance cannot be negative")
            
        if idle_threshold is not None and (
            not np.isfinite(idle_threshold) or idle_threshold < 0
        ):
            raise ValueError("idle_threshold must be finite and non-negative")

        self.obs_mean = obs_mean
        self.obs_std = np.sqrt(obs_var + 1e-8) if obs_var is not None else None
        self.idle_threshold = idle_threshold
        self.action_space = action_space

    def act(self, observation: BaseObservation) -> BaseAction:

        if self.idle_threshold is not None and observation.rho.max() < self.idle_threshold:
            return self.action_space({})

        flat_obs = self.obs_converter.to_gym(observation)

        if self.obs_mean is not None and self.obs_std is not None:
            flat_obs = (flat_obs - self.obs_mean) / self.obs_std

        action_index = self.policy(flat_obs)

        if not isinstance(action_index, (int, np.integer)) or not (
            0 <= action_index < self.act_converter.n
        ):
            raise ValueError(f"Invalid action index: {action_index}")


        return self.act_converter.from_gym(action_index)

def timed_act(
    agent: Agent,
    observation: BaseObservation,
) -> tuple[BaseAction, float]:
    """Return the chosen action and decision latency in milliseconds."""
    start = perf_counter_ns()
    action = agent.act(observation)
    elapsed_ms = (perf_counter_ns() - start) / 1_000_000

    return action, elapsed_ms