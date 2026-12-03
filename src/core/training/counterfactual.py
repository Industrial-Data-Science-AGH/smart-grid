"""Parallel counterfactual action-branch collector for causal Graph-JEPA training.

On stressed power-grid states (``max_rho >= rho_trigger``), evaluates all
discrete topology actions from the *exact same* state via ``obs.simulate()`` to
eliminate offline action confounding and teach Graph-JEPA the true causal
effect of every busbar split and line switch.

Strict chronic partitioning (e.g. train chronics >= 30, val 15..29, held-out
benchmark test 0..14) guarantees zero data leakage into evaluation scenarios.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.envs.graph_obs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from core.envs.rl2grid_env import RL2GridEnvConfig, RL2GridGraphEnv


@dataclass(frozen=True)
class CounterfactualCollectConfig:
    """Configuration for parallel counterfactual anchor collection."""

    env_id: str = "bus14"
    difficulty: int = 0
    num_anchors: int = 2400
    n_workers: int = 10
    n_next_branches: int = 6
    rho_trigger: float = 0.85
    calm_sample_prob: float = 0.015
    max_ep_len: int = 1000
    chronic_start: int = 30
    chronic_end: int = 1004
    seed: int = 100


class CounterfactualDataset:
    """Compact in-memory dataset of stressed states and their counterfactual action outcomes."""

    def __init__(
        self,
        anchor_nodes: np.ndarray,        # (M, N, D_node), float16
        anchor_edges: np.ndarray,        # (M, N, N, D_edge), float16
        anchor_edge_masks: np.ndarray,   # (M, N, N), bool
        anchor_max_rho: np.ndarray,      # (M,), float32
        sim_max_rho: np.ndarray,         # (M, A), float32
        sim_overload_frac: np.ndarray,   # (M, A), float32
        sim_reward: np.ndarray,          # (M, A), float32
        sim_done: np.ndarray,            # (M, A), bool
        branch_action_ids: np.ndarray,   # (M, B_next), int32
        branch_next_nodes: np.ndarray,   # (M, B_next, N, D_node), float16
        branch_next_edges: np.ndarray,   # (M, B_next, N, N, D_edge), float16
        branch_next_emasks: np.ndarray,  # (M, B_next, N, N), bool
        branch_valid: np.ndarray,        # (M, B_next), bool
    ) -> None:
        self.anchor_nodes = anchor_nodes
        self.anchor_edges = anchor_edges
        self.anchor_edge_masks = anchor_edge_masks
        self.anchor_max_rho = anchor_max_rho
        self.sim_max_rho = sim_max_rho
        self.sim_overload_frac = sim_overload_frac
        self.sim_reward = sim_reward
        self.sim_done = sim_done
        self.branch_action_ids = branch_action_ids
        self.branch_next_nodes = branch_next_nodes
        self.branch_next_edges = branch_next_edges
        self.branch_next_emasks = branch_next_emasks
        self.branch_valid = branch_valid

    def __len__(self) -> int:
        return int(self.anchor_nodes.shape[0])

    @property
    def num_actions(self) -> int:
        return int(self.sim_max_rho.shape[1])

    @property
    def n_nodes(self) -> int:
        return int(self.anchor_nodes.shape[1])

    def sample_batch(
        self,
        batch_size: int,
        action_node_table: np.ndarray,
        device: torch.device | str = "cpu",
        rng: np.random.Generator | None = None,
        indices: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``batch_size`` counterfactual anchor states and all ``A`` action outcomes."""
        rng = rng or np.random.default_rng()
        if indices is None:
            idx = rng.integers(0, len(self), size=batch_size)
        else:
            idx = np.asarray(indices, dtype=np.int64)

        b_act_ids = self.branch_action_ids[idx].astype(np.int64)  # (B, B_next)

        return {
            "anchor_nodes": torch.from_numpy(self.anchor_nodes[idx]).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            "anchor_edges": torch.from_numpy(self.anchor_edges[idx]).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            "anchor_edge_masks": torch.from_numpy(self.anchor_edge_masks[idx]).to(
                device=device, non_blocking=True
            ),
            "anchor_max_rho": torch.from_numpy(self.anchor_max_rho[idx]).to(
                device=device, non_blocking=True
            ),
            "sim_max_rho": torch.from_numpy(self.sim_max_rho[idx]).to(
                device=device, non_blocking=True
            ),
            "sim_overload_frac": torch.from_numpy(self.sim_overload_frac[idx]).to(
                device=device, non_blocking=True
            ),
            "sim_reward": torch.from_numpy(self.sim_reward[idx]).to(
                device=device, non_blocking=True
            ),
            "sim_done": torch.from_numpy(self.sim_done[idx]).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            "branch_action_ids": torch.from_numpy(b_act_ids).to(
                device=device, non_blocking=True
            ),
            "branch_next_nodes": torch.from_numpy(self.branch_next_nodes[idx]).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            "branch_next_edges": torch.from_numpy(self.branch_next_edges[idx]).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            "branch_next_emasks": torch.from_numpy(self.branch_next_emasks[idx]).to(
                device=device, non_blocking=True
            ),
            "branch_valid": torch.from_numpy(self.branch_valid[idx]).to(
                device=device, non_blocking=True
            ),
            "action_node_table": torch.as_tensor(
                action_node_table, dtype=torch.float32, device=device
            ),
        }

    def stats(self) -> dict[str, float]:
        non_done = ~self.sim_done
        best_rho = np.where(non_done, self.sim_max_rho, np.inf).min(axis=1)
        a0_rho = np.where(non_done[:, 0], self.sim_max_rho[:, 0], 3.0)
        return {
            "anchors": float(len(self)),
            "mean_anchor_rho": float(self.anchor_max_rho.mean()),
            "frac_stressed": float((self.anchor_max_rho >= 0.85).mean()),
            "mean_best_rho": float(np.where(np.isfinite(best_rho), best_rho, 3.0).mean()),
            "mean_a0_rho": float(a0_rho.mean()),
            "mean_done_rate": float(self.sim_done.mean()),
            "frac_a0_not_best": float((best_rho + 0.02 < a0_rho).mean()),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            anchor_nodes=self.anchor_nodes,
            anchor_edges=self.anchor_edges,
            anchor_edge_masks=self.anchor_edge_masks,
            anchor_max_rho=self.anchor_max_rho,
            sim_max_rho=self.sim_max_rho,
            sim_overload_frac=self.sim_overload_frac,
            sim_reward=self.sim_reward,
            sim_done=self.sim_done,
            branch_action_ids=self.branch_action_ids,
            branch_next_nodes=self.branch_next_nodes,
            branch_next_edges=self.branch_next_edges,
            branch_next_emasks=self.branch_next_emasks,
            branch_valid=self.branch_valid,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CounterfactualDataset":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                anchor_nodes=d["anchor_nodes"],
                anchor_edges=d["anchor_edges"],
                anchor_edge_masks=d["anchor_edge_masks"],
                anchor_max_rho=d["anchor_max_rho"],
                sim_max_rho=d["sim_max_rho"],
                sim_overload_frac=d["sim_overload_frac"],
                sim_reward=d["sim_reward"],
                sim_done=d["sim_done"],
                branch_action_ids=d["branch_action_ids"],
                branch_next_nodes=d["branch_next_nodes"],
                branch_next_edges=d["branch_next_edges"],
                branch_next_emasks=d["branch_next_emasks"],
                branch_valid=d["branch_valid"],
            )


def _cf_worker(
    args: tuple[int, int, CounterfactualCollectConfig],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Worker collecting counterfactual branches across disjoint training/val chronics."""
    worker_id, target_anchors, cfg = args
    rng = np.random.default_rng(cfg.seed + worker_id * 4099)

    env = RL2GridGraphEnv(
        RL2GridEnvConfig(
            env_id=cfg.env_id,
            difficulty=cfg.difficulty,
            seed=cfg.seed + worker_id * 173,
            with_forecast=True,
            optimize_mem=True,
            shuffle_chronics=False,
        )
    )

    n_nodes = env.n_nodes
    num_actions = env.num_actions
    b_next = cfg.n_next_branches
    n_chronics_total = len(env.g2op_env.chronics_handler.subpaths)
    c_lo = max(0, cfg.chronic_start)
    c_hi = min(n_chronics_total, cfg.chronic_end)
    if c_hi <= c_lo:
        raise ValueError(f"Invalid chronic range [{c_lo}, {c_hi}) for total {n_chronics_total}")

    anchor_nodes = np.zeros((target_anchors, n_nodes, NODE_FEATURE_DIM), dtype=np.float16)
    anchor_edges = np.zeros((target_anchors, n_nodes, n_nodes, EDGE_FEATURE_DIM), dtype=np.float16)
    anchor_emasks = np.zeros((target_anchors, n_nodes, n_nodes), dtype=bool)
    anchor_max_rho = np.zeros((target_anchors,), dtype=np.float32)

    sim_max_rho = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_ovf_frac = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_reward = np.zeros((target_anchors, num_actions), dtype=np.float32)
    sim_done = np.zeros((target_anchors, num_actions), dtype=bool)

    branch_act_ids = np.zeros((target_anchors, b_next), dtype=np.int32)
    branch_nodes = np.zeros((target_anchors, b_next, n_nodes, NODE_FEATURE_DIM), dtype=np.float16)
    branch_edges = np.zeros((target_anchors, b_next, n_nodes, n_nodes, EDGE_FEATURE_DIM), dtype=np.float16)
    branch_emasks = np.zeros((target_anchors, b_next, n_nodes, n_nodes), dtype=bool)
    branch_valid = np.zeros((target_anchors, b_next), dtype=bool)

    collected = 0
    try:
        while collected < target_anchors:
            cid = int(rng.integers(c_lo, c_hi))
            env.g2op_env.set_id(cid)
            graph, _ = env.reset()

            # Occasionally start from a slightly perturbed topology so agent also learns
            # how to operate when substations are ALREADY split!
            if rng.random() < 0.35:
                for _ in range(int(rng.integers(1, 4))):
                    rand_a = int(rng.integers(1, num_actions))
                    sim_g, _, sim_d = env.simulate_action(rand_a)
                    if not sim_d and sim_g is not None:
                        graph, _, done_pre, _ = env.step(rand_a)
                        if done_pre:
                            break

            for _ in range(cfg.max_ep_len):
                if collected >= target_anchors:
                    break

                is_stressed = graph.max_rho >= cfg.rho_trigger
                should_record = is_stressed or (rng.random() < cfg.calm_sample_prob)

                if should_record:
                    rhos = np.full((num_actions,), 3.0, dtype=np.float32)
                    ovfs = np.ones((num_actions,), dtype=np.float32)
                    rews = np.full((num_actions,), -5.0, dtype=np.float32)
                    dones = np.ones((num_actions,), dtype=bool)
                    sim_graphs: list[Any] = [None] * num_actions

                    for aid in range(num_actions):
                        sg, sr, sd = env.simulate_action(aid)
                        dones[aid] = sd
                        rews[aid] = sr
                        if (not sd) and sg is not None:
                            rhos[aid] = min(float(sg.max_rho), 3.0)
                            ovfs[aid] = float(sg.overload_frac)
                            sim_graphs[aid] = sg

                    idx = collected
                    anchor_nodes[idx] = graph.node_features.astype(np.float16)
                    anchor_edges[idx] = graph.edge_features.astype(np.float16)
                    anchor_emasks[idx] = graph.edge_mask
                    anchor_max_rho[idx] = float(graph.max_rho)
                    sim_max_rho[idx] = rhos
                    sim_ovf_frac[idx] = ovfs
                    sim_reward[idx] = rews
                    sim_done[idx] = dones

                    # Choose informative next-state branches: top-3 safest + action 0 + random actions
                    safe_order = np.argsort(np.where(dones, 1e6 + rhos, rhos))
                    chosen: list[int] = [int(a) for a in safe_order[:3]]
                    if 0 not in chosen:
                        chosen.append(0)
                    while len(chosen) < b_next:
                        ra = int(rng.integers(0, num_actions))
                        if ra not in chosen:
                            chosen.append(ra)
                    chosen = chosen[:b_next]

                    for j, aid in enumerate(chosen):
                        branch_act_ids[idx, j] = aid
                        sg = sim_graphs[aid]
                        if (not dones[aid]) and sg is not None:
                            branch_nodes[idx, j] = sg.node_features.astype(np.float16)
                            branch_edges[idx, j] = sg.edge_features.astype(np.float16)
                            branch_emasks[idx, j] = sg.edge_mask
                            branch_valid[idx, j] = True

                    collected += 1

                    # Step real env: usually pick top-1..3 safe action so we explore deep realistic
                    # multi-step split topologies; sometimes pick exploratory action
                    safe_actions = [int(a) for a in safe_order if not dones[a]]
                    if safe_actions and rng.random() < 0.85:
                        next_aid = safe_actions[int(rng.integers(0, min(3, len(safe_actions))))]
                    else:
                        next_aid = int(rng.integers(0, num_actions))
                else:
                    next_aid = 0

                graph, _, done, _ = env.step(next_aid)
                if done:
                    break

        action_table = env.action_node_table.copy()
    finally:
        env.close()

    return (
        {
            "anchor_nodes": anchor_nodes,
            "anchor_edges": anchor_edges,
            "anchor_edge_masks": anchor_emasks,
            "anchor_max_rho": anchor_max_rho,
            "sim_max_rho": sim_max_rho,
            "sim_overload_frac": sim_ovf_frac,
            "sim_reward": sim_reward,
            "sim_done": sim_done,
            "branch_action_ids": branch_act_ids,
            "branch_next_nodes": branch_nodes,
            "branch_next_edges": branch_edges,
            "branch_next_emasks": branch_emasks,
            "branch_valid": branch_valid,
        },
        action_table,
    )


def collect_counterfactual_dataset(
    cfg: CounterfactualCollectConfig,
) -> tuple[CounterfactualDataset, np.ndarray]:
    """Collect counterfactual action branches in parallel across CPU workers."""
    n_workers = max(1, min(cfg.n_workers, cfg.num_anchors))
    base = cfg.num_anchors // n_workers
    rem = cfg.num_anchors % n_workers
    tasks = [(wid, base + (1 if wid < rem else 0), cfg) for wid in range(n_workers)]

    if n_workers == 1:
        results = [_cf_worker(tasks[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            results = pool.map(_cf_worker, tasks)

    action_table = results[0][1]
    keys = list(results[0][0].keys())
    merged = {k: np.concatenate([r[0][k] for r in results], axis=0) for k in keys}
    return CounterfactualDataset(**merged), action_table


def concat_counterfactual_datasets(datasets: list[CounterfactualDataset]) -> CounterfactualDataset:
    """Concatenate multiple :class:`CounterfactualDataset` rounds (for DAgger aggregation)."""
    if not datasets:
        raise ValueError("datasets must be non-empty")
    if len(datasets) == 1:
        return datasets[0]
    attrs = (
        "anchor_nodes",
        "anchor_edges",
        "anchor_edge_masks",
        "anchor_max_rho",
        "sim_max_rho",
        "sim_overload_frac",
        "sim_reward",
        "sim_done",
        "branch_action_ids",
        "branch_next_nodes",
        "branch_next_edges",
        "branch_next_emasks",
        "branch_valid",
    )
    merged = {a: np.concatenate([getattr(ds, a) for ds in datasets], axis=0) for a in attrs}
    return CounterfactualDataset(**merged)
