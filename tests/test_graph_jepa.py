"""Tests for SIGReg anti-collapse regularizer and Action-Conditioned Graph-JEPA."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from core.agents.graph_jepa import (
    GraphEncoderConfig,
    GraphJEPAConfig,
    GraphJEPAWorldModel,
    SIGRegLoss,
    latent_health_metrics,
    sigreg_loss,
)
from core.envs import (
    ACTION_NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    RL2GridEnvConfig,
    RL2GridGraphEnv,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_sigreg_module_matches_functional() -> None:
    z = torch.randn(128, 64, device=DEVICE)
    mod = SIGRegLoss(num_slices=32, num_integration_points=17, t_max=3.0).to(DEVICE)

    g1 = torch.Generator(device=DEVICE).manual_seed(1234)
    g2 = torch.Generator(device=DEVICE).manual_seed(1234)

    l_fn = sigreg_loss(z, num_slices=32, num_integration_points=17, t_max=3.0, generator=g1)
    l_mod = mod(z, generator=g2)

    assert torch.allclose(l_fn, l_mod, atol=1e-4, rtol=1e-4)


def test_sigreg_penalizes_collapsed_and_low_rank_latents() -> None:
    torch.manual_seed(0)
    z_gauss = torch.randn(512, 64, device=DEVICE)
    z_zeros = torch.zeros(512, 64, device=DEVICE)
    z_const = torch.full((512, 64), 2.5, device=DEVICE)
    # Dimensional collapse: rank-1 (all dims are copies of 1 Gaussian variable)
    z_rank1 = torch.randn(512, 1, device=DEVICE).expand(512, 64).contiguous()

    loss_gauss = sigreg_loss(z_gauss, num_slices=64).item()
    loss_zeros = sigreg_loss(z_zeros, num_slices=64).item()
    loss_const = sigreg_loss(z_const, num_slices=64).item()
    loss_rank1 = sigreg_loss(z_rank1, num_slices=64).item()

    assert loss_zeros > loss_gauss * 20.0
    assert loss_const > loss_gauss * 20.0
    assert loss_rank1 > loss_gauss * 5.0


def test_sigreg_gradient_uncollapses_latent_cloud() -> None:
    torch.manual_seed(7)
    # Start near-collapsed (std = 0.05)
    z_param = torch.nn.Parameter(torch.randn(256, 32, device=DEVICE) * 0.05)
    opt = torch.optim.Adam([z_param], lr=0.1)
    reg = SIGRegLoss(num_slices=64).to(DEVICE)

    init_metrics = latent_health_metrics(z_param)
    assert init_metrics["latent/std_mean"] < 0.1

    for _ in range(80):
        opt.zero_grad()
        loss = reg(z_param)
        loss.backward()
        opt.step()

    final_metrics = latent_health_metrics(z_param)
    assert 0.75 < final_metrics["latent/std_mean"] < 1.25
    assert final_metrics["latent/rank_ratio"] > 0.80


def test_graph_jepa_cross_grid_size_transfer_and_attention_maps() -> None:
    cfg = GraphJEPAConfig(
        encoder=GraphEncoderConfig(
            node_in_dim=NODE_FEATURE_DIM,
            edge_in_dim=EDGE_FEATURE_DIM,
            d_model=64,
            latent_dim=64,
            n_heads=4,
            n_layers=2,
        ),
        num_actions=50,
    )
    model = GraphJEPAWorldModel(cfg).to(DEVICE)

    # Exact same weights process both bus14 (N=28) and bus36 (N=72)
    for n_nodes in (28, 72):
        nodes = torch.randn(4, n_nodes, NODE_FEATURE_DIM, device=DEVICE)
        edges = torch.randn(4, n_nodes, n_nodes, EDGE_FEATURE_DIM, device=DEVICE)
        emask = torch.rand(4, n_nodes, n_nodes, device=DEVICE) > 0.8
        nmask = torch.ones(4, n_nodes, dtype=torch.bool, device=DEVICE)

        h, z, attns = model.encode(nodes, edges, emask, node_mask=nmask, return_attn=True)
        assert h.shape == (4, n_nodes, 64)
        assert z.shape == (4, 64)
        assert attns is not None and len(attns) == 2
        assert attns[0].shape == (4, 4, n_nodes, n_nodes)
        assert torch.allclose(attns[0].sum(dim=-1), torch.ones(4, 4, n_nodes, device=DEVICE), atol=1e-5)

        act_seq = torch.randn(4, 5, n_nodes, ACTION_NODE_FEATURE_DIM, device=DEVICE)
        act_ids = torch.randint(0, 50, (4, 5), device=DEVICE)
        h_pred, z_pred = model.predictor.rollout(h, z, act_seq, action_id_seq=act_ids, node_mask=nmask)
        assert h_pred.shape == (4, 5, n_nodes, 64)
        assert z_pred.shape == (4, 5, 64)


def test_end_to_end_real_bus14_training_step_on_gpu_bf16() -> None:
    env = RL2GridGraphEnv(RL2GridEnvConfig(env_id="bus14", difficulty=0, seed=123, with_forecast=False))
    rng = np.random.default_rng(123)
    horizon = 5
    batch_size = 8

    # Collect short real trajectories from bus14
    node_seqs, edge_seqs, emask_seqs = [], [], []
    act_node_seqs, act_id_seqs = [], []
    rew_seqs, done_seqs, rho_seqs, ovf_seqs, valid_seqs = [], [], [], [], []

    try:
        for ep in range(batch_size):
            g, _ = env.reset(seed=100 + ep)
            # Advance a random warmup offset so episodes span diverse times of day
            for _ in range(int(rng.integers(0, 30))):
                g, _, d_warm, _ = env.step(0)
                if d_warm:
                    g, _ = env.reset(seed=200 + ep)
            ns = [g.node_features]
            es = [g.edge_features]
            ms = [g.edge_mask]
            a_nodes, a_ids, rs, ds, rhos, ovfs, valids = [], [], [], [], [], [], []
            alive = True
            for _ in range(horizon):
                aid = int(rng.integers(0, env.num_actions)) if rng.random() < 0.3 else 0
                if alive:
                    g_next, r, d, _ = env.step(aid)
                    ns.append(g_next.node_features)
                    es.append(g_next.edge_features)
                    ms.append(g_next.edge_mask)
                    a_nodes.append(env.action_node_table[aid])
                    a_ids.append(aid)
                    rs.append(r)
                    ds.append(float(d))
                    rhos.append(g_next.max_rho)
                    ovfs.append(g_next.overload_frac)
                    valids.append(1.0)
                    if d:
                        alive = False
                else:
                    # Pad post-terminal steps with last state and valid=0
                    ns.append(ns[-1])
                    es.append(es[-1])
                    ms.append(ms[-1])
                    a_nodes.append(env.action_node_table[0])
                    a_ids.append(0)
                    rs.append(0.0)
                    ds.append(1.0)
                    rhos.append(rhos[-1])
                    ovfs.append(ovfs[-1])
                    valids.append(0.0)

            node_seqs.append(np.stack(ns))
            edge_seqs.append(np.stack(es))
            emask_seqs.append(np.stack(ms))
            act_node_seqs.append(np.stack(a_nodes))
            act_id_seqs.append(np.asarray(a_ids, dtype=np.int64))
            rew_seqs.append(np.asarray(rs, dtype=np.float32))
            done_seqs.append(np.asarray(ds, dtype=np.float32))
            rho_seqs.append(np.asarray(rhos, dtype=np.float32))
            ovf_seqs.append(np.asarray(ovfs, dtype=np.float32))
            valid_seqs.append(np.asarray(valids, dtype=np.float32))
    finally:
        env.close()

    batch = {
        "node_seq": torch.as_tensor(np.stack(node_seqs), device=DEVICE),
        "edge_seq": torch.as_tensor(np.stack(edge_seqs), device=DEVICE),
        "edge_mask_seq": torch.as_tensor(np.stack(emask_seqs), device=DEVICE),
        "action_node_seq": torch.as_tensor(np.stack(act_node_seqs), device=DEVICE),
        "action_id_seq": torch.as_tensor(np.stack(act_id_seqs), device=DEVICE),
        "reward_seq": torch.as_tensor(np.stack(rew_seqs), device=DEVICE),
        "done_seq": torch.as_tensor(np.stack(done_seqs), device=DEVICE),
        "max_rho_seq": torch.as_tensor(np.stack(rho_seqs), device=DEVICE),
        "overload_frac_seq": torch.as_tensor(np.stack(ovf_seqs), device=DEVICE),
        "valid_step_mask": torch.as_tensor(np.stack(valid_seqs), device=DEVICE),
    }

    cfg = GraphJEPAConfig(
        encoder=GraphEncoderConfig(d_model=128, latent_dim=64, n_heads=4, n_layers=3),
        num_actions=50,
    )
    model = GraphJEPAWorldModel(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    losses = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss, metrics = model.compute_world_model_loss(**batch)
        assert torch.isfinite(loss), f"Non-finite loss: {metrics}"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grad_norm), f"Non-finite grad norm: {grad_norm}"
        opt.step()
        losses.append(metrics["loss/total"])

    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    # Verify no representation collapse after optimization steps
    assert metrics["latent/std_mean"] > 0.3
    assert metrics["latent/rank_ratio"] > 0.15

    # Verify eval mode single-sample (B=1) inference works cleanly with BatchNorm projector
    model.eval()
    with torch.no_grad():
        h1, z1, _ = model.encode(
            batch["node_seq"][:1, 0],
            batch["edge_seq"][:1, 0],
            batch["edge_mask_seq"][:1, 0],
        )
        logits, val = model.policy_and_value(z1)
    assert h1.shape == (1, 28, 128)
    assert z1.shape == (1, 64)
    assert logits.shape == (1, 50)
    assert val.shape == (1,)
    assert torch.all(torch.isfinite(z1)) and torch.all(torch.isfinite(logits))
