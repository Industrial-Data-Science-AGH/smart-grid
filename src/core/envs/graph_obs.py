"""Dynamic Busbar Graph representation for Grid2Op power grid observations and actions.

Every substation ``s in {0, ..., n_sub - 1}`` is represented by two busbar nodes:
``2*s`` (Bus 1) and ``2*s + 1`` (Bus 2), giving ``N = 2 * n_sub`` nodes per grid
(28 for ``bus14``, 72 for ``bus36``, 236 for ``bus118``).

When a topology action splits a substation, generators, loads, storages, and
transmission line endpoints physically re-attach between Bus 1 and Bus 2 according
to ``obs.topo_vect``, dynamically changing the graph adjacency matrix on every step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

NODE_FEATURE_DIM: int = 18
EDGE_FEATURE_DIM: int = 14
ACTION_NODE_FEATURE_DIM: int = 4

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "is_active",
    "is_bus_2",
    "gen_p_sum",
    "gen_q_sum",
    "gen_pmax_sum",
    "gen_margin_up",
    "gen_margin_down",
    "gen_curtailment",
    "load_p_sum",
    "load_q_sum",
    "storage_charge",
    "storage_power",
    "v_pu_dev",
    "sin_theta",
    "cos_theta",
    "sub_cooldown",
    "line_degree",
    "max_incident_rho",
)

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "is_connected",
    "is_sibling",
    "line_count",
    "rho_max",
    "rho_mean",
    "is_overloaded",
    "p_flow",
    "q_flow",
    "sin_dtheta",
    "cos_dtheta",
    "overflow_ratio",
    "cooldown_max",
    "disconnected_count",
    "maintenance_soon",
)


@dataclass
class GridGraph:
    """Single-step dynamic busbar graph extracted from a Grid2Op observation."""

    node_features: np.ndarray  # (N, NODE_FEATURE_DIM), float32
    edge_features: np.ndarray  # (N, N, EDGE_FEATURE_DIM), float32
    edge_mask: np.ndarray      # (N, N), bool
    node_mask: np.ndarray      # (N,), bool
    max_rho: float
    overload_frac: float


class BusbarGraphConverter:
    """Converts Grid2Op observations and topology actions into dynamic busbar graphs.

    The converter caches static grid metadata from the environment once upon creation,
    then performs fast NumPy conversions on every observation step.
    """

    def __init__(self, g2op_env: Any, power_scale: float = 100.0) -> None:
        self.power_scale = float(power_scale)

        obs = g2op_env.current_obs
        if obs is None:
            obs = g2op_env.reset()

        self.n_sub: int = int(obs.n_sub)
        self.n_nodes: int = 2 * self.n_sub
        self.n_line: int = int(obs.n_line)
        self.n_gen: int = int(obs.n_gen)
        self.n_load: int = int(obs.n_load)
        self.n_storage: int = int(getattr(obs, "n_storage", 0))

        self.sub_info: np.ndarray = np.asarray(obs.sub_info, dtype=np.int64)
        self.gen_to_subid: np.ndarray = np.asarray(obs.gen_to_subid, dtype=np.int64)
        self.gen_pos_topo: np.ndarray = np.asarray(obs.gen_pos_topo_vect, dtype=np.int64)
        self.load_to_subid: np.ndarray = np.asarray(obs.load_to_subid, dtype=np.int64)
        self.load_pos_topo: np.ndarray = np.asarray(obs.load_pos_topo_vect, dtype=np.int64)
        self.line_or_subid: np.ndarray = np.asarray(obs.line_or_to_subid, dtype=np.int64)
        self.line_ex_subid: np.ndarray = np.asarray(obs.line_ex_to_subid, dtype=np.int64)
        self.line_or_pos_topo: np.ndarray = np.asarray(obs.line_or_pos_topo_vect, dtype=np.int64)
        self.line_ex_pos_topo: np.ndarray = np.asarray(obs.line_ex_pos_topo_vect, dtype=np.int64)

        if self.n_storage > 0:
            self.storage_to_subid: np.ndarray = np.asarray(obs.storage_to_subid, dtype=np.int64)
            self.storage_pos_topo: np.ndarray = np.asarray(obs.storage_pos_topo_vect, dtype=np.int64)
        else:
            self.storage_to_subid = np.empty(0, dtype=np.int64)
            self.storage_pos_topo = np.empty(0, dtype=np.int64)

        self.gen_pmax: np.ndarray = np.asarray(g2op_env.gen_pmax, dtype=np.float32)
        self.max_overflow_allowed: float = float(
            max(getattr(g2op_env.parameters, "NB_TIMESTEP_OVERFLOW_ALLOWED", 2), 1)
        )
        self.max_line_cooldown: float = float(
            max(getattr(g2op_env.parameters, "NB_TIMESTEP_COOLDOWN_LINE", 3), 1)
        )
        self.max_sub_cooldown: float = float(
            max(getattr(g2op_env.parameters, "NB_TIMESTEP_COOLDOWN_SUB", 3), 1)
        )

        # Estimate per-substation nominal voltage (kV) from initial observation
        # so multi-voltage grids (e.g. 142 kV / 22 kV / 13.2 kV) normalize to ~0 p.u. deviation
        self.v_nom_sub: np.ndarray = self._estimate_nominal_voltages(obs)

        # Precompute mapping from each topo_vect entry to its substation id
        self.topo_to_subid: np.ndarray = np.repeat(np.arange(self.n_sub, dtype=np.int64), self.sub_info)

        # Static sibling indices (2s <-> 2s+1)
        subs = np.arange(self.n_sub, dtype=np.int64)
        self._bus1_idx = 2 * subs
        self._bus2_idx = 2 * subs + 1

    def _estimate_nominal_voltages(self, obs: Any) -> np.ndarray:
        v_sum = np.zeros(self.n_sub, dtype=np.float64)
        v_cnt = np.zeros(self.n_sub, dtype=np.float64)

        def _acc(sub_ids: np.ndarray, vals: np.ndarray) -> None:
            valid = np.isfinite(vals) & (vals > 1e-3)
            if np.any(valid):
                np.add.at(v_sum, sub_ids[valid], vals[valid])
                np.add.at(v_cnt, sub_ids[valid], 1.0)

        _acc(self.gen_to_subid, np.asarray(obs.gen_v, dtype=np.float64))
        _acc(self.load_to_subid, np.asarray(obs.load_v, dtype=np.float64))
        _acc(self.line_or_subid, np.asarray(obs.v_or, dtype=np.float64))
        _acc(self.line_ex_subid, np.asarray(obs.v_ex, dtype=np.float64))

        v_nom = np.where(v_cnt > 0, v_sum / np.maximum(v_cnt, 1.0), 1.0)
        return v_nom.astype(np.float32)

    @staticmethod
    def _bus_nodes(sub_ids: np.ndarray, bus_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(node_indices, connected_mask)`` mapping ``(sub, bus in {1, 2}) -> 2*sub + (bus-1)``."""
        connected = (bus_ids == 1) | (bus_ids == 2)
        bus_offset = np.clip(bus_ids - 1, 0, 1)
        return 2 * sub_ids + bus_offset, connected

    def obs_to_graph(self, obs: Any) -> GridGraph:
        """Convert a Grid2Op observation into a :class:`GridGraph`."""
        n = self.n_nodes
        ps = self.power_scale

        topo = np.asarray(obs.topo_vect, dtype=np.int64)
        node_feat = np.zeros((n, NODE_FEATURE_DIM), dtype=np.float32)
        node_feat[self._bus2_idx, 1] = 1.0  # is_bus_2

        # Substation cooldown applies to both busbars of a substation
        sub_cd = np.asarray(obs.time_before_cooldown_sub, dtype=np.float32) / self.max_sub_cooldown
        node_feat[self._bus1_idx, 15] = sub_cd
        node_feat[self._bus2_idx, 15] = sub_cd

        # Track element counts, voltages, and phase angles per busbar node
        elem_count = np.zeros(n, dtype=np.float32)
        v_pu_sum = np.zeros(n, dtype=np.float32)
        v_pu_cnt = np.zeros(n, dtype=np.float32)
        sin_sum = np.zeros(n, dtype=np.float32)
        cos_sum = np.zeros(n, dtype=np.float32)
        ang_cnt = np.zeros(n, dtype=np.float32)

        def _acc_voltage_angle(nodes: np.ndarray, sub_ids: np.ndarray, v_vals: np.ndarray, theta_deg: np.ndarray) -> None:
            if nodes.size == 0:
                return
            v_valid = np.isfinite(v_vals) & (v_vals > 1e-3)
            if np.any(v_valid):
                v_dev = np.clip((v_vals[v_valid] / self.v_nom_sub[sub_ids[v_valid]]) - 1.0, -2.0, 2.0)
                np.add.at(v_pu_sum, nodes[v_valid], v_dev)
                np.add.at(v_pu_cnt, nodes[v_valid], 1.0)
            t_valid = np.isfinite(theta_deg)
            if np.any(t_valid):
                rad = np.deg2rad(theta_deg[t_valid])
                np.add.at(sin_sum, nodes[t_valid], np.sin(rad))
                np.add.at(cos_sum, nodes[t_valid], np.cos(rad))
                np.add.at(ang_cnt, nodes[t_valid], 1.0)

        # --- Generators ---
        gen_nodes, gen_ok = self._bus_nodes(self.gen_to_subid, topo[self.gen_pos_topo])
        if np.any(gen_ok):
            gn = gen_nodes[gen_ok]
            gs = self.gen_to_subid[gen_ok]
            np.add.at(elem_count, gn, 1.0)
            np.add.at(node_feat[:, 2], gn, np.asarray(obs.gen_p, dtype=np.float32)[gen_ok] / ps)
            np.add.at(node_feat[:, 3], gn, np.asarray(obs.gen_q, dtype=np.float32)[gen_ok] / ps)
            np.add.at(node_feat[:, 4], gn, self.gen_pmax[gen_ok] / ps)
            np.add.at(node_feat[:, 5], gn, np.asarray(obs.gen_margin_up, dtype=np.float32)[gen_ok] / ps)
            np.add.at(node_feat[:, 6], gn, np.asarray(obs.gen_margin_down, dtype=np.float32)[gen_ok] / ps)
            if hasattr(obs, "curtailment") and len(obs.curtailment) == self.n_gen:
                np.add.at(node_feat[:, 7], gn, np.asarray(obs.curtailment, dtype=np.float32)[gen_ok])
            _acc_voltage_angle(
                gn,
                gs,
                np.asarray(obs.gen_v, dtype=np.float32)[gen_ok],
                np.asarray(obs.gen_theta, dtype=np.float32)[gen_ok],
            )

        # --- Loads ---
        load_nodes, load_ok = self._bus_nodes(self.load_to_subid, topo[self.load_pos_topo])
        if np.any(load_ok):
            ln = load_nodes[load_ok]
            ls = self.load_to_subid[load_ok]
            np.add.at(elem_count, ln, 1.0)
            np.add.at(node_feat[:, 8], ln, np.asarray(obs.load_p, dtype=np.float32)[load_ok] / ps)
            np.add.at(node_feat[:, 9], ln, np.asarray(obs.load_q, dtype=np.float32)[load_ok] / ps)
            _acc_voltage_angle(
                ln,
                ls,
                np.asarray(obs.load_v, dtype=np.float32)[load_ok],
                np.asarray(obs.load_theta, dtype=np.float32)[load_ok],
            )

        # --- Storages (e.g. bus118-MOB-v0) ---
        if self.n_storage > 0:
            st_nodes, st_ok = self._bus_nodes(self.storage_to_subid, topo[self.storage_pos_topo])
            if np.any(st_ok):
                sn = st_nodes[st_ok]
                np.add.at(elem_count, sn, 1.0)
                np.add.at(node_feat[:, 10], sn, np.asarray(obs.storage_charge, dtype=np.float32)[st_ok] / ps)
                np.add.at(node_feat[:, 11], sn, np.asarray(obs.storage_power, dtype=np.float32)[st_ok] / ps)

        # --- Transmission lines (dynamic endpoints based on bus assignment) ---
        edge_feat = np.zeros((n, n, EDGE_FEATURE_DIM), dtype=np.float32)
        edge_mask = np.zeros((n, n), dtype=bool)

        # Always add sibling busbar edges (2s <-> 2s+1) so the model knows substation pairs
        edge_mask[self._bus1_idx, self._bus2_idx] = True
        edge_mask[self._bus2_idx, self._bus1_idx] = True
        edge_feat[self._bus1_idx, self._bus2_idx, 1] = 1.0
        edge_feat[self._bus2_idx, self._bus1_idx, 1] = 1.0

        line_status = np.asarray(obs.line_status, dtype=bool)
        rho = np.nan_to_num(np.asarray(obs.rho, dtype=np.float32), nan=0.0, posinf=5.0, neginf=0.0)
        p_or = np.nan_to_num(np.asarray(obs.p_or, dtype=np.float32), nan=0.0) / ps
        q_or = np.nan_to_num(np.asarray(obs.q_or, dtype=np.float32), nan=0.0) / ps
        p_ex = np.nan_to_num(np.asarray(obs.p_ex, dtype=np.float32), nan=0.0) / ps
        q_ex = np.nan_to_num(np.asarray(obs.q_ex, dtype=np.float32), nan=0.0) / ps
        v_or = np.asarray(obs.v_or, dtype=np.float32)
        v_ex = np.asarray(obs.v_ex, dtype=np.float32)
        theta_or = np.asarray(obs.theta_or, dtype=np.float32)
        theta_ex = np.asarray(obs.theta_ex, dtype=np.float32)
        ovf = np.asarray(obs.timestep_overflow, dtype=np.float32) / self.max_overflow_allowed
        line_cd = np.asarray(obs.time_before_cooldown_line, dtype=np.float32) / self.max_line_cooldown
        next_maint = np.asarray(obs.time_next_maintenance, dtype=np.int64)
        maint_soon = ((next_maint >= 0) & (next_maint <= 12)).astype(np.float32)

        or_nodes, or_ok = self._bus_nodes(self.line_or_subid, topo[self.line_or_pos_topo])
        ex_nodes, ex_ok = self._bus_nodes(self.line_ex_subid, topo[self.line_ex_pos_topo])

        active_lines = line_status & or_ok & ex_ok
        rho_sum_pair = np.zeros((n, n), dtype=np.float32)
        cnt_pair = np.zeros((n, n), dtype=np.float32)
        line_deg = np.zeros(n, dtype=np.float32)
        max_inc_rho = np.zeros(n, dtype=np.float32)

        # Accumulate active transmission lines (handles parallel lines cleanly via max rho + sum flow)
        for line_id in np.flatnonzero(active_lines):
            u = int(or_nodes[line_id])
            v = int(ex_nodes[line_id])
            r_l = float(rho[line_id])
            dtheta_rad = float(np.deg2rad(theta_or[line_id] - theta_ex[line_id]))
            s_dt = float(np.sin(dtheta_rad))
            c_dt = float(np.cos(dtheta_rad))
            is_ovf = 1.0 if r_l >= 1.0 else 0.0
            ovf_l = float(ovf[line_id])
            cd_l = float(line_cd[line_id])
            ms_l = float(maint_soon[line_id])

            elem_count[u] += 1.0
            elem_count[v] += 1.0
            line_deg[u] += 1.0
            line_deg[v] += 1.0
            if r_l > max_inc_rho[u]:
                max_inc_rho[u] = r_l
            if r_l > max_inc_rho[v]:
                max_inc_rho[v] = r_l

            for a, b, pf, qf, sd in (
                (u, v, float(p_or[line_id]), float(q_or[line_id]), s_dt),
                (v, u, float(p_ex[line_id]), float(q_ex[line_id]), -s_dt),
            ):
                edge_mask[a, b] = True
                edge_feat[a, b, 0] = 1.0  # is_connected
                cnt_pair[a, b] += 1.0
                rho_sum_pair[a, b] += r_l
                if r_l >= edge_feat[a, b, 3]:
                    edge_feat[a, b, 3] = r_l  # rho_max
                    edge_feat[a, b, 8] = sd   # sin_dtheta of most stressed parallel line
                    edge_feat[a, b, 9] = c_dt
                edge_feat[a, b, 5] = max(edge_feat[a, b, 5], is_ovf)
                edge_feat[a, b, 6] += pf
                edge_feat[a, b, 7] += qf
                edge_feat[a, b, 10] = max(edge_feat[a, b, 10], ovf_l)
                edge_feat[a, b, 11] = max(edge_feat[a, b, 11], cd_l)
                edge_feat[a, b, 13] = max(edge_feat[a, b, 13], ms_l)

        # Record disconnected lines between default Bus-1 endpoints so model sees outages & reconnect cooldowns
        for line_id in np.flatnonzero(~active_lines):
            u = int(2 * self.line_or_subid[line_id])
            v = int(2 * self.line_ex_subid[line_id])
            cd_l = float(line_cd[line_id])
            ms_l = float(maint_soon[line_id])
            for a, b in ((u, v), (v, u)):
                edge_mask[a, b] = True
                edge_feat[a, b, 12] += 1.0
                edge_feat[a, b, 11] = max(edge_feat[a, b, 11], cd_l)
                edge_feat[a, b, 13] = max(edge_feat[a, b, 13], ms_l)

        has_active_pair = cnt_pair > 0
        edge_feat[has_active_pair, 2] = cnt_pair[has_active_pair] / 2.0
        edge_feat[has_active_pair, 4] = rho_sum_pair[has_active_pair] / cnt_pair[has_active_pair]

        # Voltage & phase angles from active line endpoints
        if np.any(active_lines):
            _acc_voltage_angle(
                or_nodes[active_lines],
                self.line_or_subid[active_lines],
                v_or[active_lines],
                theta_or[active_lines],
            )
            _acc_voltage_angle(
                ex_nodes[active_lines],
                self.line_ex_subid[active_lines],
                v_ex[active_lines],
                theta_ex[active_lines],
            )

        # Finalize node features
        node_feat[:, 0] = (elem_count > 0).astype(np.float32)  # is_active
        has_v = v_pu_cnt > 0
        node_feat[has_v, 12] = v_pu_sum[has_v] / v_pu_cnt[has_v]
        has_ang = ang_cnt > 0
        node_feat[has_ang, 13] = sin_sum[has_ang] / ang_cnt[has_ang]
        node_feat[has_ang, 14] = cos_sum[has_ang] / ang_cnt[has_ang]
        node_feat[:, 16] = line_deg / 10.0
        node_feat[:, 17] = max_inc_rho

        # Clean any stray non-finite numbers from diverged states
        np.nan_to_num(node_feat, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
        np.nan_to_num(edge_feat, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)

        max_rho = float(rho.max()) if rho.size > 0 else 0.0
        overload_frac = float((rho >= 1.0).mean()) if rho.size > 0 else 0.0
        node_mask = np.ones(n, dtype=bool)

        return GridGraph(
            node_features=node_feat,
            edge_features=edge_feat,
            edge_mask=edge_mask,
            node_mask=node_mask,
            max_rho=max_rho,
            overload_frac=overload_frac,
        )

    def encode_action(self, g2op_action: Any) -> np.ndarray:
        """Encode a Grid2Op topology action as graph-aligned node deltas ``(N, 4)``.

        Channels:
        - ``0``: ``sub_impacted`` (1.0 on both busbars of any modified substation)
        - ``1``: fraction of substation elements toggled via ``change_bus`` or set to Bus 1
        - ``2``: fraction of substation elements set to Bus 2 (or toggled for bus splitting)
        - ``3``: line status change on endpoint substations (``+1`` reconnect, ``-1`` disconnect, ``0.5`` toggle)
        """
        feat = np.zeros((self.n_nodes, ACTION_NODE_FEATURE_DIM), dtype=np.float32)

        # Bus modifications
        set_bus = np.asarray(getattr(g2op_action, "set_bus", np.zeros(0)), dtype=np.int64)
        chg_bus = np.asarray(getattr(g2op_action, "change_bus", np.zeros(0)), dtype=bool)

        if set_bus.size == self.topo_to_subid.size:
            set1 = set_bus == 1
            set2 = set_bus == 2
            if np.any(set1) or np.any(set2):
                cnt1 = np.bincount(self.topo_to_subid[set1], minlength=self.n_sub).astype(np.float32)
                cnt2 = np.bincount(self.topo_to_subid[set2], minlength=self.n_sub).astype(np.float32)
                impacted = (cnt1 + cnt2) > 0
                feat[self._bus1_idx[impacted], 0] = 1.0
                feat[self._bus2_idx[impacted], 0] = 1.0
                feat[self._bus1_idx, 1] += cnt1 / np.maximum(self.sub_info, 1)
                feat[self._bus2_idx, 2] += cnt2 / np.maximum(self.sub_info, 1)

        if chg_bus.size == self.topo_to_subid.size and np.any(chg_bus):
            cnt_chg = np.bincount(self.topo_to_subid[chg_bus], minlength=self.n_sub).astype(np.float32)
            impacted = cnt_chg > 0
            frac = cnt_chg / np.maximum(self.sub_info, 1)
            feat[self._bus1_idx[impacted], 0] = 1.0
            feat[self._bus2_idx[impacted], 0] = 1.0
            feat[self._bus1_idx, 1] += frac
            feat[self._bus2_idx, 2] += frac

        # Line status modifications
        set_line = np.asarray(getattr(g2op_action, "line_set_status", np.zeros(0)), dtype=np.int64)
        chg_line = np.asarray(getattr(g2op_action, "line_change_status", np.zeros(0)), dtype=bool)

        if set_line.size == self.n_line and np.any(set_line != 0):
            for lid in np.flatnonzero(set_line != 0):
                val = 1.0 if set_line[lid] > 0 else -1.0
                for sid in (self.line_or_subid[lid], self.line_ex_subid[lid]):
                    feat[2 * sid, 0] = 1.0
                    feat[2 * sid + 1, 0] = 1.0
                    feat[2 * sid, 3] += val
                    feat[2 * sid + 1, 3] += val

        if chg_line.size == self.n_line and np.any(chg_line):
            for lid in np.flatnonzero(chg_line):
                for sid in (self.line_or_subid[lid], self.line_ex_subid[lid]):
                    feat[2 * sid, 0] = 1.0
                    feat[2 * sid + 1, 0] = 1.0
                    feat[2 * sid, 3] += 0.5
                    feat[2 * sid + 1, 3] += 0.5

        return feat

    def build_action_table(self, g2op_env: Any, action_vectors: Sequence[np.ndarray]) -> np.ndarray:
        """Precompute ``(num_actions, N, 4)`` graph-aligned features for a discrete action list."""
        table = np.zeros((len(action_vectors), self.n_nodes, ACTION_NODE_FEATURE_DIM), dtype=np.float32)
        for idx, vec in enumerate(action_vectors):
            act = g2op_env.action_space.from_vect(vec) if isinstance(vec, np.ndarray) else vec
            table[idx] = self.encode_action(act)
        return table


def collate_graphs(
    graphs: Sequence[GridGraph],
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Batch a sequence of :class:`GridGraph` instances (pads automatically if sizes differ)."""
    max_n = max(g.node_features.shape[0] for g in graphs)
    bsz = len(graphs)

    nodes = np.zeros((bsz, max_n, NODE_FEATURE_DIM), dtype=np.float32)
    edges = np.zeros((bsz, max_n, max_n, EDGE_FEATURE_DIM), dtype=np.float32)
    edge_masks = np.zeros((bsz, max_n, max_n), dtype=bool)
    node_masks = np.zeros((bsz, max_n), dtype=bool)
    max_rhos = np.zeros((bsz,), dtype=np.float32)
    overload_fracs = np.zeros((bsz,), dtype=np.float32)

    for i, g in enumerate(graphs):
        n = g.node_features.shape[0]
        nodes[i, :n] = g.node_features
        edges[i, :n, :n] = g.edge_features
        edge_masks[i, :n, :n] = g.edge_mask
        node_masks[i, :n] = g.node_mask
        max_rhos[i] = g.max_rho
        overload_fracs[i] = g.overload_frac

    return {
        "node_features": torch.as_tensor(nodes, device=device),
        "edge_features": torch.as_tensor(edges, device=device),
        "edge_mask": torch.as_tensor(edge_masks, device=device),
        "node_mask": torch.as_tensor(node_masks, device=device),
        "max_rho": torch.as_tensor(max_rhos, device=device),
        "overload_frac": torch.as_tensor(overload_fracs, device=device),
    }
