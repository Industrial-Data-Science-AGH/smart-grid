"""Unit tests for System 1 + System 2 LatentMPCPlanner and Runtime Safety Shield."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from core.agents.graph_jepa import (
    GraphEncoderConfig,
    GraphJEPAConfig,
    GraphJEPAWorldModel,
    LatentMPCPlanner,
    MPCConfig,
    load_world_model_checkpoint,
)
from core.envs import RL2GridEnvConfig, RL2GridGraphEnv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_planner_system1_bypass_and_system2_rollout() -> None:
    env = RL2GridGraphEnv(RL2GridEnvConfig(env_id="bus14", difficulty=0, seed=7, with_forecast=True))
    try:
        graph, _ = env.reset(seed=7)
        model = GraphJEPAWorldModel(
            GraphJEPAConfig(
                encoder=GraphEncoderConfig(d_model=64, latent_dim=32, n_heads=4, n_layers=2),
                num_actions=env.num_actions,
            )
        ).to(DEVICE)

        # System 1 bypass when threshold is higher than current max_rho
        p_sys1 = LatentMPCPlanner(
            model,
            env.action_node_table,
            cfg=MPCConfig(rho_trigger=graph.max_rho + 0.5, use_shield=False),
            device=DEVICE,
        )
        res1 = p_sys1.plan(graph, env=env)
        assert not res1.triggered_system2
        assert res1.action_id == 0
        assert res1.n_sim_calls == 0

        # System 2 pure latent MPC when threshold is lower than current max_rho
        p_sys2 = LatentMPCPlanner(
            model,
            env.action_node_table,
            cfg=MPCConfig(horizon=5, rho_trigger=0.0, use_shield=False),
            device=DEVICE,
        )
        res2 = p_sys2.plan(graph, env=env)
        assert res2.triggered_system2
        assert 0 <= res2.action_id < env.num_actions
        assert res2.n_sim_calls == 0
        assert len(res2.top_candidates) >= 5
        assert len(res2.top_candidates[0].pred_max_rho_seq) == 5

        # System 2 + Runtime Safety Shield (verifies top-K via obs.simulate without mutating env)
        step_before = env.g2op_env.nb_time_step
        p_shield = LatentMPCPlanner(
            model,
            env.action_node_table,
            cfg=MPCConfig(horizon=5, rho_trigger=0.0, use_shield=True, shield_top_k=4),
            device=DEVICE,
        )
        res3 = p_shield.plan(graph, env=env)
        assert env.g2op_env.nb_time_step == step_before
        assert res3.triggered_system2
        assert 4 <= res3.n_sim_calls <= 5
        assert all(c.shield_checked for c in res3.top_candidates)
        assert 0 <= res3.action_id < env.num_actions
    finally:
        env.close()


def test_checkpoint_load_if_present() -> None:
    ckpt = Path("checkpoint/graph_jepa_bus14_d0_wm.pt")
    if not ckpt.exists():
        return
    model, act_table, payload = load_world_model_checkpoint(str(ckpt), device=DEVICE)
    assert payload["env_id"] == "bus14"
    assert act_table.shape == (50, 28, 4)
    assert not model.training
