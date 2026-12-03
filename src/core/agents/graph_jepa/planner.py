"""System 1 + System 2 Latent MPC Planner with optional Runtime Safety Shield.

Uses a trained :class:`~core.agents.graph_jepa.world_model.GraphJEPAWorldModel`
to evaluate candidate topology actions over a multi-step latent horizon in a
single batched GPU pass, with an optional 1-step ``obs.simulate()`` safety shield
for clean ablations (pure Graph-JEPA vs Graph-JEPA + Shield).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from core.agents.graph_jepa.world_model import GraphJEPAWorldModel
from core.envs.graph_obs import GridGraph
from core.envs.rl2grid_env import RL2GridGraphEnv


@dataclass(frozen=True)
class MPCConfig:
    """Configuration for :class:`LatentMPCPlanner`."""

    horizon: int = 5
    gamma: float = 0.95
    rho_trigger: float = 0.85
    max_candidates: int = 50
    continuation_mode: Literal["idle", "policy"] = "idle"

    # Multi-step scoring weights
    w_reward: float = 0.25
    w_done: float = 8.0
    w_rho: float = 4.0
    w_rho_excess: float = 6.0
    rho_safe_margin: float = 0.95
    w_overload_frac: float = 2.0
    w_terminal_value: float = 0.0  # Enabled (>0) once critic is trained via online RL
    w_switch_cost: float = 0.02

    # Optional Runtime Safety Shield (1-step AC-PF via obs.simulate on top-K MPC actions)
    use_shield: bool = False
    shield_top_k: int = 5
    shield_rho_weight: float = 6.0


@dataclass
class CandidateEval:
    """Detailed evaluation of a single candidate action (useful for Copilot UI & debugging)."""

    action_id: int
    mpc_score: float
    pred_max_rho_seq: list[float]
    pred_done_prob_max: float
    pred_reward_sum: float
    shield_checked: bool = False
    shield_safe: bool = True
    shield_sim_rho: float | None = None
    final_score: float = 0.0


@dataclass
class PlanResult:
    """Output of a single planning step."""

    action_id: int
    triggered_system2: bool
    latency_ms: float
    top_candidates: list[CandidateEval]
    n_sim_calls: int = 0


class LatentMPCPlanner:
    """Hybrid System 1 (fast idle) + System 2 (Graph-JEPA latent rollout + optional shield)."""

    def __init__(
        self,
        model: GraphJEPAWorldModel,
        action_node_table: np.ndarray,
        cfg: MPCConfig | None = None,
        device: torch.device | str = "cuda",
        use_bf16: bool = True,
    ) -> None:
        self.model = model
        self.model.eval()
        self.cfg = cfg or MPCConfig()
        self.device = torch.device(device)
        self.use_bf16 = (
            use_bf16
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.num_actions = int(action_node_table.shape[0])
        self.action_node_table = torch.as_tensor(
            action_node_table,
            dtype=torch.float32,
            device=self.device,
        )  # (A, N, 4)

    @torch.no_grad()
    def plan(
        self,
        graph: GridGraph,
        env: RL2GridGraphEnv | None = None,
    ) -> PlanResult:
        """Choose an action for ``graph``. Pass ``env`` when ``cfg.use_shield=True``."""
        t0 = time.perf_counter()

        # System 1: stay idle when the grid has comfortable thermal margin
        if graph.max_rho < self.cfg.rho_trigger:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PlanResult(
                action_id=0,
                triggered_system2=False,
                latency_ms=dt_ms,
                top_candidates=[],
                n_sim_calls=0,
            )

        # System 2: encode current busbar graph once
        nodes = torch.as_tensor(graph.node_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        edges = torch.as_tensor(graph.edge_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        emask = torch.as_tensor(graph.edge_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            h_0, z_0, _ = self.model.encode(nodes, edges, emask)

            # Candidate selection: evaluate all actions when small (bus14 d=0), else top-M via policy prior
            if self.num_actions <= self.cfg.max_candidates:
                cand_ids = torch.arange(self.num_actions, device=self.device, dtype=torch.long)
            else:
                logits, _ = self.model.policy_and_value(z_0)
                k = min(self.cfg.max_candidates, self.num_actions)
                topk_ids = torch.topk(logits.squeeze(0), k=k).indices
                # Always guarantee action 0 (do_nothing) is included
                if not bool((topk_ids == 0).any()):
                    topk_ids = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), topk_ids[:-1]])
                cand_ids = topk_ids

            n_cand = cand_ids.shape[0]
            h_curr = h_0.expand(n_cand, -1, -1)
            z_curr = z_0.expand(n_cand, -1)

            horizon = self.cfg.horizon
            rewards_k: list[torch.Tensor] = []
            done_probs_k: list[torch.Tensor] = []
            max_rhos_k: list[torch.Tensor] = []
            ovf_fracs_k: list[torch.Tensor] = []

            for k in range(horizon):
                if k == 0:
                    a_k = cand_ids
                elif self.cfg.continuation_mode == "policy":
                    pol_logits, _ = self.model.policy_and_value(z_curr)
                    a_k = pol_logits.argmax(dim=-1)
                else:
                    a_k = torch.zeros(n_cand, dtype=torch.long, device=self.device)

                act_nodes_k = self.action_node_table[a_k]  # (M, N, 4)
                h_curr, z_curr = self.model.predictor.step(
                    h_curr,
                    z_curr,
                    act_nodes_k,
                    action_ids=a_k,
                )
                aux = self.model.predict_aux(z_curr)
                rewards_k.append(aux["reward"].float())
                done_probs_k.append(torch.sigmoid(aux["done_logit"].float()))
                max_rhos_k.append(aux["max_rho"].float())
                ovf_fracs_k.append(aux["overload_frac"].float())

            if self.cfg.w_terminal_value != 0.0:
                _, v_term = self.model.policy_and_value(z_curr)
                v_term = v_term.float()
            else:
                v_term = torch.zeros(n_cand, dtype=torch.float32, device=self.device)

        # Aggregate discounted risk-aware MPC objective: (M, H)
        rew_mat = torch.stack(rewards_k, dim=1)
        done_mat = torch.stack(done_probs_k, dim=1)
        rho_mat = torch.stack(max_rhos_k, dim=1)
        ovf_mat = torch.stack(ovf_fracs_k, dim=1)

        gammas = torch.pow(
            torch.tensor(self.cfg.gamma, device=self.device, dtype=torch.float32),
            torch.arange(horizon, device=self.device, dtype=torch.float32),
        ).unsqueeze(0)  # (1, H)

        rho_excess = torch.clamp(rho_mat - self.cfg.rho_safe_margin, min=0.0)
        step_util = (
            self.cfg.w_reward * rew_mat
            - self.cfg.w_done * done_mat
            - self.cfg.w_rho * rho_mat
            - self.cfg.w_rho_excess * rho_excess
            - self.cfg.w_overload_frac * ovf_mat
        )
        switch_pen = self.cfg.w_switch_cost * (cand_ids != 0).float()
        mpc_scores = (
            (step_util * gammas).sum(dim=1)
            + self.cfg.w_terminal_value * (self.cfg.gamma**horizon) * v_term
            - switch_pen
        )

        # Move compact summary to CPU for ranking & optional safety shielding
        order = torch.argsort(mpc_scores, descending=True).cpu().tolist()
        cand_ids_np = cand_ids.cpu().numpy()
        mpc_scores_np = mpc_scores.cpu().numpy()
        rho_np = rho_mat.cpu().numpy()
        done_np = done_mat.cpu().numpy()
        rew_np = rew_mat.cpu().numpy()

        top_k = max(self.cfg.shield_top_k, 5)
        ranked: list[CandidateEval] = []
        for idx in order[:top_k]:
            ranked.append(
                CandidateEval(
                    action_id=int(cand_ids_np[idx]),
                    mpc_score=float(mpc_scores_np[idx]),
                    pred_max_rho_seq=[float(x) for x in rho_np[idx]],
                    pred_done_prob_max=float(done_np[idx].max()),
                    pred_reward_sum=float(rew_np[idx].sum()),
                    final_score=float(mpc_scores_np[idx]),
                )
            )

        n_sim_calls = 0
        if self.cfg.use_shield:
            if env is None:
                raise ValueError("env must be provided when cfg.use_shield=True")

            # Ensure do_nothing (0) is also checked as a safe fallback reference
            shield_list = ranked[: self.cfg.shield_top_k]
            if all(c.action_id != 0 for c in shield_list):
                zero_pos = int(np.where(cand_ids_np == 0)[0][0])
                shield_list = list(shield_list) + [
                    CandidateEval(
                        action_id=0,
                        mpc_score=float(mpc_scores_np[zero_pos]),
                        pred_max_rho_seq=[float(x) for x in rho_np[zero_pos]],
                        pred_done_prob_max=float(done_np[zero_pos].max()),
                        pred_reward_sum=float(rew_np[zero_pos].sum()),
                        final_score=float(mpc_scores_np[zero_pos]),
                    )
                ]

            for cand in shield_list:
                sim_g, sim_r, sim_done = env.simulate_action(cand.action_id)
                n_sim_calls += 1
                cand.shield_checked = True
                if sim_done or sim_g is None:
                    cand.shield_safe = False
                    cand.shield_sim_rho = float("inf")
                    cand.final_score = -1e9
                else:
                    cand.shield_safe = True
                    cand.shield_sim_rho = float(sim_g.max_rho)
                    # Blend verified 1-step physical safety with Graph-JEPA's multi-step lookahead
                    cand.final_score = (
                        cand.mpc_score
                        - self.cfg.shield_rho_weight * cand.shield_sim_rho
                        + 0.25 * float(sim_r)
                    )

            shield_list.sort(key=lambda c: c.final_score, reverse=True)
            chosen_action = shield_list[0].action_id
            top_out = shield_list
        else:
            chosen_action = ranked[0].action_id
            top_out = ranked

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PlanResult(
            action_id=chosen_action,
            triggered_system2=True,
            latency_ms=dt_ms,
            top_candidates=top_out,
            n_sim_calls=n_sim_calls,
        )


def load_world_model_checkpoint(
    ckpt_path: str,
    device: torch.device | str = "cuda",
) -> tuple[GraphJEPAWorldModel, np.ndarray, dict[str, Any]]:
    """Restore a saved :class:`GraphJEPAWorldModel` checkpoint and its action table."""
    from core.agents.graph_jepa.encoder import GraphEncoderConfig
    from core.agents.graph_jepa.predictor import PredictorConfig
    from core.agents.graph_jepa.world_model import GraphJEPAConfig

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = dict(payload["config"])
    enc_cfg = GraphEncoderConfig(**raw_cfg.pop("encoder"))
    pred_cfg = PredictorConfig(**raw_cfg.pop("predictor"))
    cfg = GraphJEPAConfig(encoder=enc_cfg, predictor=pred_cfg, **raw_cfg)

    model = GraphJEPAWorldModel(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    action_table = np.asarray(payload["action_node_table"], dtype=np.float32)
    return model, action_table, payload
