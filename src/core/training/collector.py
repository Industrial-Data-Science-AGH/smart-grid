"""Parallel multi-process Grid2Op trajectory collector for Graph-JEPA pretraining.

Spawns independent CPU workers running LightSimBackend environments with a diverse
mixture of exploratory policies (safe-idle, stress-triggered switching, active
topology probing) to populate a :class:`GraphSequenceReplayBuffer` rapidly.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.envs.graph_obs import GridGraph
from core.envs.rl2grid_env import RL2GridEnvConfig, RL2GridGraphEnv
from core.training.replay_buffer import GraphSequenceReplayBuffer


@dataclass(frozen=True)
class CollectionConfig:
    """Configuration for parallel exploratory data collection."""

    env_id: str = "bus14"
    difficulty: int = 0
    total_steps: int = 20_000
    n_workers: int = 8
    max_ep_len: int = 512
    seed: int = 42
    high_risk_rho: float = 0.85


def _choose_exploratory_action(
    mode: str,
    max_rho: float,
    num_actions: int,
    rng: np.random.Generator,
) -> int:
    """Diverse mixture policy covering normal diurnal flow, topology changes, and cascades."""
    if mode == "idle_probe":
        # Long realistic episodes across diurnal load/renewable curves + rare probes
        if rng.random() < 0.04:
            return int(rng.integers(1, num_actions))
        return 0
    if mode == "stress_switch":
        # Stay idle when safe, aggressively probe topology interventions under thermal stress
        prob = 0.70 if max_rho >= 0.85 else 0.05
        if rng.random() < prob:
            return int(rng.integers(1, num_actions))
        return 0
    # "active_explore": frequent bus-splitting & line switches for sharp action-conditioned dynamics
    if rng.random() < 0.30:
        return int(rng.integers(1, num_actions))
    return 0


def _collect_worker(args: tuple[int, int, CollectionConfig]) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Worker entrypoint collecting ``target_steps`` transitions in one process."""
    worker_id, target_steps, cfg = args
    rng = np.random.default_rng(cfg.seed + worker_id * 1009)
    modes = ("idle_probe", "stress_switch", "active_explore")
    mode_probs = (0.35, 0.40, 0.25)

    env = RL2GridGraphEnv(
        RL2GridEnvConfig(
            env_id=cfg.env_id,
            difficulty=cfg.difficulty,
            seed=cfg.seed + worker_id * 131,
            with_forecast=False,
            optimize_mem=True,
            shuffle_chronics=True,
        )
    )

    episodes: list[dict[str, Any]] = []
    collected = 0
    try:
        while collected < target_steps:
            mode = str(rng.choice(modes, p=mode_probs))
            graph, _ = env.reset()
            graphs = [graph]
            actions: list[int] = []
            rewards: list[float] = []
            dones: list[bool] = []

            ep_budget = min(cfg.max_ep_len, target_steps - collected)
            for _ in range(ep_budget):
                aid = _choose_exploratory_action(mode, graph.max_rho, env.num_actions, rng)
                next_graph, reward, done, _ = env.step(aid)
                graphs.append(next_graph)
                actions.append(aid)
                rewards.append(reward)
                dones.append(done)
                graph = next_graph
                collected += 1
                if done:
                    break

            if actions:
                # Pack compactly to minimize IPC pickling overhead
                episodes.append(
                    {
                        "nodes": np.stack([g.node_features.astype(np.float16) for g in graphs]),
                        "edges": np.stack([g.edge_features.astype(np.float16) for g in graphs]),
                        "edge_masks": np.stack([g.edge_mask for g in graphs]),
                        "max_rhos": np.asarray([g.max_rho for g in graphs], dtype=np.float32),
                        "overload_fracs": np.asarray([g.overload_frac for g in graphs], dtype=np.float32),
                        "actions": np.asarray(actions, dtype=np.int32),
                        "rewards": np.asarray(rewards, dtype=np.float32),
                        "dones": np.asarray(dones, dtype=bool),
                    }
                )
        action_table = env.action_node_table.copy()
    finally:
        env.close()

    return episodes, action_table


def _ingest_packed_episodes(
    buf: GraphSequenceReplayBuffer,
    packed_episodes: list[dict[str, Any]],
) -> None:
    """Unpack compact worker episode dicts directly into a replay buffer."""
    for ep in packed_episodes:
        nodes = ep["nodes"]
        edges = ep["edges"]
        emasks = ep["edge_masks"]
        max_rhos = ep["max_rhos"]
        ovfs = ep["overload_fracs"]
        n_nodes = nodes.shape[1]
        node_mask = np.ones((n_nodes,), dtype=bool)
        graphs = [
            GridGraph(
                node_features=nodes[i],
                edge_features=edges[i],
                edge_mask=emasks[i],
                node_mask=node_mask,
                max_rho=float(max_rhos[i]),
                overload_frac=float(ovfs[i]),
            )
            for i in range(len(nodes))
        ]
        buf.add_episode(
            graphs=graphs,
            actions=ep["actions"].tolist(),
            rewards=ep["rewards"].tolist(),
            dones=ep["dones"].tolist(),
        )


def collect_replay_buffer(
    cfg: CollectionConfig,
) -> tuple[GraphSequenceReplayBuffer, np.ndarray]:
    """Collect ``cfg.total_steps`` transitions using ``cfg.n_workers`` parallel workers.

    Returns:
        ``(replay_buffer, action_node_table)``
    """
    n_workers = max(1, min(cfg.n_workers, cfg.total_steps))
    base = cfg.total_steps // n_workers
    rem = cfg.total_steps % n_workers
    worker_tasks = [
        (wid, base + (1 if wid < rem else 0), cfg)
        for wid in range(n_workers)
    ]

    if n_workers == 1:
        results = [_collect_worker(worker_tasks[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            results = pool.map(_collect_worker, worker_tasks)

    all_episodes: list[dict[str, Any]] = []
    action_table = results[0][1]
    for eps, _ in results:
        all_episodes.extend(eps)

    # Extra slots for terminal observations (1 per episode)
    total_slots = sum(len(ep["nodes"]) for ep in all_episodes)
    n_nodes = int(action_table.shape[1])
    buf = GraphSequenceReplayBuffer(
        capacity=max(total_slots, 16),
        n_nodes=n_nodes,
        high_risk_rho=cfg.high_risk_rho,
    )
    _ingest_packed_episodes(buf, all_episodes)
    return buf, action_table
