"""RL2Grid-compatible Grid2Op environment wrapper emitting dynamic busbar graphs.

Uses the exact scenario definitions, rewards, parameters, and precomputed
discrete topology action spaces from ``third_party/RL2Grid`` without modifying
any vendored files, while exposing:
- Dynamic :class:`~core.envs.graph_obs.GridGraph` observations
- Precomputed graph-aligned action table ``(A, N, 4)``
- Optional ``with_forecast=True`` so ``obs.simulate(action)`` works for Safety Shielding
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grid2op
import numpy as np
from grid2op.Chronics import Multifolder, MultifolderWithCache
from grid2op.Reward import CombinedReward
from lightsim2grid import LightSimBackend

from .graph_obs import BusbarGraphConverter, GridGraph

# Locate vendored RL2Grid root relative to repo root: src/core/envs/rl2grid_env.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]
RL2GRID_ROOT = REPO_ROOT / "third_party" / "RL2Grid"
RL2GRID_ENV_DIR = RL2GRID_ROOT / "env"


def _import_rl2grid_rewards() -> dict[str, Any]:
    """Import RL2Grid reward classes without mutating third_party/RL2Grid."""
    rl2grid_str = str(RL2GRID_ROOT)
    if rl2grid_str not in sys.path:
        sys.path.insert(0, rl2grid_str)
    from env.reward import (  # type: ignore[import-not-found]
        DistanceRewardv1,
        FlatRewardv1,
        LineMarginReward,
        OverloadReward,
        RedispRewardv1,
    )

    return {
        "FlatRewardv1": FlatRewardv1,
        "RedispRewardv1": RedispRewardv1,
        "OverloadReward": OverloadReward,
        "LineMarginReward": LineMarginReward,
        "DistanceRewardv1": DistanceRewardv1,
    }


@dataclass(frozen=True)
class RL2GridEnvConfig:
    """Configuration matching RL2Grid benchmark tasks."""

    env_id: str = "bus14"
    difficulty: int = 0
    seed: int = 0
    eval_env: bool = False
    with_forecast: bool = True
    optimize_mem: bool = True
    shuffle_chronics: bool = True


class RL2GridGraphEnv:
    """Grid2Op environment wrapper producing :class:`GridGraph` states and RL2Grid metrics."""

    def __init__(self, cfg: RL2GridEnvConfig | None = None) -> None:
        self.cfg = cfg or RL2GridEnvConfig()

        with (RL2GRID_ENV_DIR / "scenario.json").open("r", encoding="utf-8") as f:
            scenario_cfg = json.load(f)

        envs_cfg = scenario_cfg["environments"]
        if self.cfg.env_id not in envs_cfg:
            raise ValueError(f"Unknown env_id={self.cfg.env_id!r}; available: {list(envs_cfg)}")

        env_spec = envs_cfg[self.cfg.env_id]
        max_diff = int(env_spec["difficulty"])
        if not (0 <= self.cfg.difficulty < max_diff):
            raise ValueError(f"difficulty={self.cfg.difficulty} out of range [0, {max_diff - 1}]")

        action_file = RL2GRID_ENV_DIR / "action_spaces" / f"{self.cfg.env_id}_action_space.npy"
        if not action_file.exists():
            raise FileNotFoundError(
                f"Missing unzipped action space {action_file}. "
                f"Run: python scripts/setup_action_spaces.py {self.cfg.env_id}"
            )

        rew = _import_rl2grid_rewards()
        other_rewards: dict[str, Any] = {}
        if self.cfg.eval_env:
            other_rewards["redispatchReward"] = rew["RedispRewardv1"]()
            other_rewards["lineMarginReward"] = rew["LineMarginReward"]()
            other_rewards["overloadReward"] = rew["OverloadReward"](constrained=False)
            other_rewards["topologyReward"] = rew["DistanceRewardv1"]()

        self.g2op_env = grid2op.make(
            env_spec["grid2op_id"],
            reward_class=CombinedReward,
            backend=LightSimBackend(),
            other_rewards=other_rewards,
            chronics_class=Multifolder if self.cfg.optimize_mem else MultifolderWithCache,
        )

        if self.cfg.optimize_mem:
            self.g2op_env.chronics_handler.set_chunk_size(100)
        else:
            self.g2op_env.chronics_handler.reset()

        # Match RL2Grid CombinedReward exactly
        cr = self.g2op_env.get_reward_instance()
        cr.addReward("FlatReward", rew["FlatRewardv1"](per_timestep=1), 1.0)
        if not self.cfg.eval_env:
            cr.addReward("redispatchReward", rew["RedispRewardv1"](), 0.5)
            cr.addReward("overloadReward", rew["OverloadReward"](constrained=False), 1.0)
        cr.initialize(self.g2op_env)

        # Match RL2Grid parameters (1 substation / 1 line change per step)
        params = self.g2op_env.parameters
        params.MAX_LINE_STATUS_CHANGED = 1
        params.MAX_SUB_CHANGED = 1
        self.g2op_env.change_parameters(params)

        self.g2op_env.seed(self.cfg.seed)
        if self.cfg.shuffle_chronics:
            self.g2op_env.chronics_handler.shuffle()

        # Load RL2Grid discrete topology action list (same geometric scaling as RL2Grid)
        raw_actions = np.load(action_file, allow_pickle=True)
        n_actions_by_diff = np.geomspace(50, len(raw_actions), num=max_diff).astype(int)
        n_actions = int(n_actions_by_diff[self.cfg.difficulty])
        self._action_vectors: list[np.ndarray] = list(raw_actions[:n_actions])
        self._actions: list[Any] = [self.g2op_env.action_space.from_vect(v) for v in self._action_vectors]

        self.num_actions: int = len(self._actions)
        self.max_episode_steps: int = int(self.g2op_env.chronics_handler.max_episode_duration())

        # Initial reset so converter can read static topology & nominal voltages
        self._obs = self.g2op_env.reset()
        self.converter = BusbarGraphConverter(self.g2op_env)
        self.action_node_table: np.ndarray = self.converter.build_action_table(
            self.g2op_env, self._actions
        )
        self._episode_return: float = 0.0
        self._episode_steps: int = 0

    @property
    def n_nodes(self) -> int:
        return self.converter.n_nodes

    @property
    def current_obs(self) -> Any:
        return self._obs

    def get_action(self, action_id: int) -> Any:
        return self._actions[int(action_id)]

    def reset(self, seed: int | None = None) -> tuple[GridGraph, dict[str, Any]]:
        if seed is not None:
            self.g2op_env.seed(seed)
        self._obs = self.g2op_env.reset()
        self._episode_return = 0.0
        self._episode_steps = 0
        graph = self.converter.obs_to_graph(self._obs)
        return graph, {"max_rho": graph.max_rho, "overload_frac": graph.overload_frac}

    def step(self, action_id: int) -> tuple[GridGraph, float, bool, dict[str, Any]]:
        act = self._actions[int(action_id)]
        obs, reward, done, info = self.g2op_env.step(act)
        self._obs = obs
        reward_f = float(reward)
        done_b = bool(done)
        self._episode_return += reward_f
        self._episode_steps += 1

        graph = self.converter.obs_to_graph(obs)
        out_info: dict[str, Any] = {
            "max_rho": graph.max_rho,
            "overload_frac": graph.overload_frac,
            "is_illegal": bool(info.get("is_illegal", False)),
            "is_ambiguous": bool(info.get("is_ambiguous", False)),
            "rewards": info.get("rewards", {}),
            "step": self._episode_steps,
        }
        if done_b:
            out_info["episode"] = {
                "return": self._episode_return,
                "length": self._episode_steps,
                "survival": float(self.g2op_env.nb_time_step) / float(max(self.max_episode_steps, 1)),
            }
        return graph, reward_f, done_b, out_info

    def simulate_action(self, action_id: int) -> tuple[GridGraph | None, float, bool]:
        """Run fast 1-step AC power flow forecast via ``obs.simulate`` (for Safety Shield)."""
        if not self.cfg.with_forecast:
            raise RuntimeError("Forecasting disabled (set with_forecast=True in RL2GridEnvConfig)")
        sim_obs, sim_reward, sim_done, _ = self._obs.simulate(self._actions[int(action_id)])
        if sim_done:
            return None, float(sim_reward), True
        return self.converter.obs_to_graph(sim_obs), float(sim_reward), False

    def close(self) -> None:
        self.g2op_env.close()
