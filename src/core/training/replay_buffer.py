"""Memory-efficient sequence replay buffer for dynamic Grid2Op busbar graphs.

Stores transitions in compact ``float16`` / ``bool`` ring-buffer arrays and
samples valid multi-step sequences ``(t, t+1, ..., t+K)`` without ever crossing
episode boundaries or the ring-buffer write boundary. Supports risk-stratified
oversampling of high-overload / blackout sequences for rare-event learning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from core.envs.graph_obs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, GridGraph


class GraphSequenceReplayBuffer:
    """Ring buffer of dynamic busbar graph transitions with K-step sequence sampling."""

    def __init__(
        self,
        capacity: int,
        n_nodes: int,
        node_dim: int = NODE_FEATURE_DIM,
        edge_dim: int = EDGE_FEATURE_DIM,
        high_risk_rho: float = 0.85,
    ) -> None:
        if capacity < 4:
            raise ValueError(f"capacity must be >= 4, got {capacity}")
        self.capacity = int(capacity)
        self.n_nodes = int(n_nodes)
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.high_risk_rho = float(high_risk_rho)

        # Store current state s_t and transition outcomes (a_t, r_t, done_t, next_obs metrics).
        # Next state s_{t+1} is stored at slot (idx + 1) when not terminal, or in next_* for terminal steps.
        self.nodes = np.zeros((capacity, n_nodes, node_dim), dtype=np.float16)
        self.edges = np.zeros((capacity, n_nodes, n_nodes, edge_dim), dtype=np.float16)
        self.edge_masks = np.zeros((capacity, n_nodes, n_nodes), dtype=bool)

        self.actions = np.zeros((capacity,), dtype=np.int32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=bool)
        self.next_max_rhos = np.zeros((capacity,), dtype=np.float32)
        self.next_overload_fracs = np.zeros((capacity,), dtype=np.float32)
        self.cur_max_rhos = np.zeros((capacity,), dtype=np.float32)
        # Episode id tags every stored state so sequences never leak across episode boundaries.
        self.episode_ids = np.full((capacity,), -1, dtype=np.int64)
        # Marks slots that contain the terminal observation s_T (no outgoing transition)
        self.is_terminal_obs = np.zeros((capacity,), dtype=bool)

        self._ptr: int = 0
        self._size: int = 0
        self._next_ep_id: int = 0
        self._dirty_index_cache: bool = True
        self._cached_horizon: int = -1
        self._valid_starts: np.ndarray = np.empty(0, dtype=np.int64)
        self._risky_starts: np.ndarray = np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        return self._size

    @property
    def num_transitions(self) -> int:
        if self._size == 0:
            return 0
        return int((~self.is_terminal_obs[: self._size]).sum())

    def _write_slot(
        self,
        graph: GridGraph,
        action: int,
        reward: float,
        done: bool,
        next_max_rho: float,
        next_overload_frac: float,
        episode_id: int,
        is_terminal_obs: bool,
    ) -> None:
        i = self._ptr
        self.nodes[i] = graph.node_features.astype(np.float16)
        self.edges[i] = graph.edge_features.astype(np.float16)
        self.edge_masks[i] = graph.edge_mask
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        self.cur_max_rhos[i] = graph.max_rho
        self.next_max_rhos[i] = next_max_rho
        self.next_overload_fracs[i] = next_overload_frac
        self.episode_ids[i] = episode_id
        self.is_terminal_obs[i] = is_terminal_obs

        self._ptr = (self._ptr + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1
        self._dirty_index_cache = True

    def add_episode(
        self,
        graphs: list[GridGraph],
        actions: list[int],
        rewards: list[float],
        dones: list[bool],
    ) -> None:
        """Append a complete or truncated episode of ``T`` transitions (``T + 1`` graphs)."""
        n_steps = len(actions)
        if n_steps == 0:
            return
        if len(graphs) != n_steps + 1:
            raise ValueError(f"Expected len(graphs) == len(actions) + 1, got {len(graphs)} vs {n_steps}")

        ep_id = self._next_ep_id
        self._next_ep_id += 1

        for t in range(n_steps):
            self._write_slot(
                graph=graphs[t],
                action=int(actions[t]),
                reward=float(rewards[t]),
                done=bool(dones[t]),
                next_max_rho=float(graphs[t + 1].max_rho),
                next_overload_frac=float(graphs[t + 1].overload_frac),
                episode_id=ep_id,
                is_terminal_obs=False,
            )

        # Store final observation s_T so step T-1 always has a real encoded target s_T
        self._write_slot(
            graph=graphs[-1],
            action=0,
            reward=0.0,
            done=True,
            next_max_rho=float(graphs[-1].max_rho),
            next_overload_frac=float(graphs[-1].overload_frac),
            episode_id=ep_id,
            is_terminal_obs=True,
        )

    def _rebuild_start_indices(self, horizon: int) -> None:
        """Precompute valid sequence start indices and high-risk/blackout start indices."""
        n = self._size
        if n < 2:
            self._valid_starts = np.empty(0, dtype=np.int64)
            self._risky_starts = np.empty(0, dtype=np.int64)
            self._cached_horizon = horizon
            self._dirty_index_cache = False
            return

        # A start index s is valid if slot s is a real transition (not terminal obs)
        # AND slot (s + 1) % cap belongs to the same episode AND we don't cross the ring write pointer
        # on the very first step (s -> s+1). Subsequent steps inside the same episode can be
        # shorter than K (they are cleanly masked after terminal done=True!).
        idx = np.arange(n, dtype=np.int64)
        nxt = (idx + 1) % self.capacity

        valid = (~self.is_terminal_obs[idx]) & (self.episode_ids[idx] >= 0)
        if self._size == self.capacity:
            # Never cross write pointer from (ptr - 1) to ptr
            valid &= nxt != self._ptr
        else:
            valid &= nxt < self._size
        valid &= self.episode_ids[nxt] == self.episode_ids[idx]

        valid_starts = np.flatnonzero(valid)

        # Identify sequences whose window [s, s + horizon) encounters a blackout or high thermal stress
        risky_mask = np.zeros(len(valid_starts), dtype=bool)
        if len(valid_starts) > 0:
            ep0 = self.episode_ids[valid_starts]
            for k in range(horizon):
                pos = (valid_starts + k) % self.capacity
                in_bounds = (pos < self._size) if self._size < self.capacity else np.ones_like(pos, dtype=bool)
                same_ep = in_bounds & (self.episode_ids[pos] == ep0) & (~self.is_terminal_obs[pos])
                is_risky_k = same_ep & (
                    self.dones[pos]
                    | (self.cur_max_rhos[pos] >= self.high_risk_rho)
                    | (self.next_max_rhos[pos] >= self.high_risk_rho)
                )
                risky_mask |= is_risky_k

        self._valid_starts = valid_starts
        self._risky_starts = valid_starts[risky_mask]
        self._cached_horizon = horizon
        self._dirty_index_cache = False

    def num_valid_starts(self, horizon: int) -> int:
        if self._dirty_index_cache or self._cached_horizon != horizon:
            self._rebuild_start_indices(horizon)
        return len(self._valid_starts)

    def sample_sequences(
        self,
        batch_size: int,
        horizon: int,
        action_node_table: np.ndarray,
        device: torch.device | str = "cpu",
        risky_frac: float = 0.25,
        rng: np.random.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample a batch of ``K``-step graph trajectories for Graph-JEPA training.

        Sequences that reach a terminal state before step ``K`` are padded cleanly
        with the terminal observation and ``valid_step_mask = 0`` for post-terminal steps.
        """
        if self._dirty_index_cache or self._cached_horizon != horizon:
            self._rebuild_start_indices(horizon)

        if len(self._valid_starts) == 0:
            raise RuntimeError("Replay buffer has no valid sequences to sample.")

        rng = rng or np.random.default_rng()

        # Stratified mix: risky_frac from high-rho / blackout windows, remainder uniform
        n_risky = int(round(batch_size * risky_frac)) if len(self._risky_starts) > 0 else 0
        n_uniform = batch_size - n_risky

        starts_parts = []
        if n_uniform > 0:
            starts_parts.append(rng.choice(self._valid_starts, size=n_uniform, replace=True))
        if n_risky > 0:
            starts_parts.append(rng.choice(self._risky_starts, size=n_risky, replace=True))
        starts = np.concatenate(starts_parts, axis=0)
        rng.shuffle(starts)

        # Vectorized K-step slot gathering (avoids Python inner loop + cuts H2D transfer via float16)
        seq_len = horizon + 1
        cap = self.capacity
        full = self._size == cap

        ep0 = self.episode_ids[starts]  # (B,)
        slots = np.empty((batch_size, seq_len), dtype=np.int64)
        slots[:, 0] = starts

        act_ids = np.zeros((batch_size, horizon), dtype=np.int64)
        rewards = np.zeros((batch_size, horizon), dtype=np.float32)
        dones = np.zeros((batch_size, horizon), dtype=np.float32)
        max_rhos = np.zeros((batch_size, horizon), dtype=np.float32)
        ovf_fracs = np.zeros((batch_size, horizon), dtype=np.float32)
        valid_mask = np.zeros((batch_size, horizon), dtype=np.float32)

        cur_rhos = self.cur_max_rhos[starts].astype(np.float32, copy=True)
        last_valid = starts.copy()
        alive = np.ones((batch_size,), dtype=bool)

        for k in range(horizon):
            cur_slot = (starts + k) % cap
            nxt_slot = (starts + k + 1) % cap
            crosses_ptr = (nxt_slot == self._ptr) if full else np.zeros(batch_size, dtype=bool)
            in_range = np.ones(batch_size, dtype=bool) if full else (nxt_slot < self._size)

            can_step = (
                alive
                & in_range
                & (~crosses_ptr)
                & (~self.is_terminal_obs[cur_slot])
                & (self.episode_ids[cur_slot] == ep0)
                & (self.episode_ids[nxt_slot] == ep0)
            )

            next_slot_safe = np.where(can_step, nxt_slot, last_valid)
            slots[:, k + 1] = next_slot_safe

            act_ids[:, k] = np.where(can_step, self.actions[cur_slot], 0)
            rewards[:, k] = np.where(can_step, self.rewards[cur_slot], 0.0)
            d_k = self.dones[cur_slot]
            dones[:, k] = np.where(can_step, d_k.astype(np.float32), 1.0)
            max_rhos[:, k] = np.where(can_step, self.next_max_rhos[cur_slot], self.cur_max_rhos[last_valid])
            ovf_fracs[:, k] = np.where(can_step, self.next_overload_fracs[cur_slot], 0.0)
            valid_mask[:, k] = can_step.astype(np.float32)

            last_valid = next_slot_safe
            alive = can_step & (~d_k)

        # Gather float16 directly and cast to float32 on target device (2x less CPU & PCIe work)
        node_seq = torch.from_numpy(self.nodes[slots]).to(device=device, dtype=torch.float32, non_blocking=True)
        edge_seq = torch.from_numpy(self.edges[slots]).to(device=device, dtype=torch.float32, non_blocking=True)
        emask_seq = torch.from_numpy(self.edge_masks[slots]).to(device=device, non_blocking=True)
        act_node_seq = torch.from_numpy(action_node_table[act_ids]).to(device=device, non_blocking=True)

        return {
            "node_seq": node_seq,
            "edge_seq": edge_seq,
            "edge_mask_seq": emask_seq,
            "action_node_seq": act_node_seq,
            "action_id_seq": torch.from_numpy(act_ids).to(device=device, non_blocking=True),
            "reward_seq": torch.from_numpy(rewards).to(device=device, non_blocking=True),
            "done_seq": torch.from_numpy(dones).to(device=device, non_blocking=True),
            "max_rho_seq": torch.from_numpy(max_rhos).to(device=device, non_blocking=True),
            "overload_frac_seq": torch.from_numpy(ovf_fracs).to(device=device, non_blocking=True),
            "valid_step_mask": torch.from_numpy(valid_mask).to(device=device, non_blocking=True),
            "init_max_rho": torch.from_numpy(cur_rhos).to(device=device, non_blocking=True),
        }

    def stats(self) -> dict[str, float]:
        """Summary statistics of stored transitions."""
        n = self._size
        if n == 0:
            return {"slots": 0, "transitions": 0, "done_rate": 0.0, "high_risk_rate": 0.0}
        trans = ~self.is_terminal_obs[:n]
        n_trans = int(trans.sum())
        if n_trans == 0:
            return {"slots": n, "transitions": 0, "done_rate": 0.0, "high_risk_rate": 0.0}
        done_rate = float(self.dones[:n][trans].mean())
        risk_rate = float((self.next_max_rhos[:n][trans] >= self.high_risk_rho).mean())
        mean_rho = float(self.next_max_rhos[:n][trans].mean())
        return {
            "slots": float(n),
            "transitions": float(n_trans),
            "done_rate": done_rate,
            "high_risk_rate": risk_rate,
            "mean_max_rho": mean_rho,
        }

    def save(self, path: str | Path) -> None:
        """Persist active buffer slice to disk as an uncompressed ``.npz`` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        n = self._size
        np.savez(
            p,
            capacity=np.int64(self.capacity),
            n_nodes=np.int64(self.n_nodes),
            node_dim=np.int64(self.node_dim),
            edge_dim=np.int64(self.edge_dim),
            high_risk_rho=np.float32(self.high_risk_rho),
            ptr=np.int64(self._ptr),
            size=np.int64(n),
            next_ep_id=np.int64(self._next_ep_id),
            nodes=self.nodes[:n],
            edges=self.edges[:n],
            edge_masks=self.edge_masks[:n],
            actions=self.actions[:n],
            rewards=self.rewards[:n],
            dones=self.dones[:n],
            cur_max_rhos=self.cur_max_rhos[:n],
            next_max_rhos=self.next_max_rhos[:n],
            next_overload_fracs=self.next_overload_fracs[:n],
            episode_ids=self.episode_ids[:n],
            is_terminal_obs=self.is_terminal_obs[:n],
        )

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None) -> "GraphSequenceReplayBuffer":
        """Load a previously saved buffer from ``.npz``."""
        with np.load(path, allow_pickle=False) as data:
            n = int(data["size"])
            cap = int(capacity) if capacity is not None else max(int(data["capacity"]), n)
            buf = cls(
                capacity=cap,
                n_nodes=int(data["n_nodes"]),
                node_dim=int(data["node_dim"]),
                edge_dim=int(data["edge_dim"]),
                high_risk_rho=float(data["high_risk_rho"]),
            )
            buf.nodes[:n] = data["nodes"]
            buf.edges[:n] = data["edges"]
            buf.edge_masks[:n] = data["edge_masks"]
            buf.actions[:n] = data["actions"]
            buf.rewards[:n] = data["rewards"]
            buf.dones[:n] = data["dones"]
            buf.cur_max_rhos[:n] = data["cur_max_rhos"]
            buf.next_max_rhos[:n] = data["next_max_rhos"]
            buf.next_overload_fracs[:n] = data["next_overload_fracs"]
            buf.episode_ids[:n] = data["episode_ids"]
            buf.is_terminal_obs[:n] = data["is_terminal_obs"]
            buf._size = n
            buf._ptr = int(data["ptr"]) % cap if n == cap else n % cap
            buf._next_ep_id = int(data["next_ep_id"])
            buf._dirty_index_cache = True
            return buf
