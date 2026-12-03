"""Unit and integration tests for Stage 3: replay buffer, collector, and offline WM training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from core.agents.graph_jepa import GraphEncoderConfig, GraphJEPAConfig, GraphJEPAWorldModel
from core.envs.graph_obs import ACTION_NODE_FEATURE_DIM, EDGE_FEATURE_DIM, NODE_FEATURE_DIM, GridGraph
from core.training import (
    CollectionConfig,
    GraphSequenceReplayBuffer,
    collect_replay_buffer,
)
from core.training.counterfactual import (
    CounterfactualCollectConfig,
    CounterfactualDataset,
    collect_counterfactual_dataset,
)
from core.training.train_counterfactual import (
    compute_counterfactual_loss,
    evaluate_counterfactual,
)
from core.training.train_world_model import evaluate_world_model


def _dummy_graph(n_nodes: int, marker: float, max_rho: float) -> GridGraph:
    nf = np.full((n_nodes, NODE_FEATURE_DIM), marker, dtype=np.float32)
    ef = np.zeros((n_nodes, n_nodes, EDGE_FEATURE_DIM), dtype=np.float32)
    em = np.eye(n_nodes, dtype=bool)
    nm = np.ones((n_nodes,), dtype=bool)
    return GridGraph(nf, ef, em, nm, max_rho=max_rho, overload_frac=float(max_rho >= 1.0))


def test_replay_buffer_respects_episode_boundaries_and_post_terminal_mask() -> None:
    buf = GraphSequenceReplayBuffer(capacity=32, n_nodes=6)
    action_table = np.zeros((5, 6, ACTION_NODE_FEATURE_DIM), dtype=np.float32)

    # Episode 0: length 2 ending in blackout (marker 10..12)
    g0 = [_dummy_graph(6, 10.0, 0.5), _dummy_graph(6, 11.0, 0.9), _dummy_graph(6, 12.0, 1.3)]
    buf.add_episode(g0, actions=[1, 2], rewards=[1.0, -5.0], dones=[False, True])

    # Episode 1: length 3 (marker 20..23)
    g1 = [
        _dummy_graph(6, 20.0, 0.4),
        _dummy_graph(6, 21.0, 0.45),
        _dummy_graph(6, 22.0, 0.5),
        _dummy_graph(6, 23.0, 0.55),
    ]
    buf.add_episode(g1, actions=[0, 3, 4], rewards=[1.0, 1.0, 1.0], dones=[False, False, False])

    assert buf.num_transitions == 5
    assert buf.num_valid_starts(horizon=4) == 5

    rng = np.random.default_rng(0)
    batch = buf.sample_sequences(batch_size=64, horizon=4, action_node_table=action_table, risky_frac=0.5, rng=rng)
    nodes = batch["node_seq"][:, :, 0, 0].numpy()  # (64, 5)
    valid = batch["valid_step_mask"].numpy()      # (64, 4)

    for b in range(64):
        start_val = nodes[b, 0]
        # Verify episode 0 (10..12) NEVER bleeds into episode 1 (20..23)
        if start_val < 15.0:
            assert np.all(nodes[b] < 15.0), f"Episode boundary crossed: {nodes[b]}"
            # At most 2 valid transitions if starting at 10, or 1 if starting at 11
            expected_valid = 2 if start_val == 10.0 else 1
            assert int(valid[b].sum()) == expected_valid
            assert np.all(valid[b, :expected_valid] == 1.0)
            assert np.all(valid[b, expected_valid:] == 0.0)
        else:
            assert np.all(nodes[b] >= 20.0), f"Episode boundary crossed: {nodes[b]}"


def test_replay_buffer_ring_wraparound_and_save_load(tmp_path: Path) -> None:
    buf = GraphSequenceReplayBuffer(capacity=10, n_nodes=4)
    action_table = np.zeros((3, 4, ACTION_NODE_FEATURE_DIM), dtype=np.float32)

    # Write 4 episodes of 3 steps each (4 * 4 = 16 slots > capacity 10) -> forces wraparound
    for ep in range(4):
        base = float(ep * 100)
        gs = [_dummy_graph(4, base + t, 0.6 + 0.1 * t) for t in range(4)]
        buf.add_episode(gs, actions=[0, 1, 2], rewards=[1.0, 1.0, 1.0], dones=[False, False, True])

    assert len(buf) == 10
    save_file = tmp_path / "buf.npz"
    buf.save(save_file)
    loaded = GraphSequenceReplayBuffer.load(save_file)
    assert len(loaded) == 10

    rng = np.random.default_rng(1)
    batch = loaded.sample_sequences(batch_size=32, horizon=3, action_node_table=action_table, rng=rng)
    nodes = batch["node_seq"][:, :, 0, 0].numpy()
    for b in range(32):
        # Every step in a sampled sequence must belong to the same 100-block episode!
        ep_blocks = np.floor(nodes[b] / 100.0)
        assert np.all(ep_blocks == ep_blocks[0]), f"Wraparound leaked across episodes: {nodes[b]}"


def test_parallel_collector_and_evaluator_smoke() -> None:
    buf, act_table = collect_replay_buffer(
        CollectionConfig(env_id="bus14", difficulty=0, total_steps=160, n_workers=2, max_ep_len=40, seed=11)
    )
    assert buf.num_transitions >= 160
    assert act_table.shape == (50, 28, ACTION_NODE_FEATURE_DIM)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = GraphJEPAConfig(
        encoder=GraphEncoderConfig(d_model=64, latent_dim=32, n_heads=4, n_layers=2),
        num_actions=50,
    )
    model = GraphJEPAWorldModel(cfg).to(device)
    val = evaluate_world_model(
        model,
        buf,
        act_table,
        horizon=5,
        device=device,
        batch_size=16,
        n_batches=2,
        use_bf16=(device.type == "cuda"),
    )
    assert np.isfinite(val["val/rho_mae@k=1"])
    assert np.isfinite(val["val/rho_mae@k=5"])
    assert np.isfinite(val["val/persist_rho_mae@k=5"])
    assert val["val/latent/effective_rank"] >= 1.0


def test_counterfactual_collector_and_causal_loss_smoke(tmp_path: Path) -> None:
    ds, act_table = collect_counterfactual_dataset(
        CounterfactualCollectConfig(
            env_id="bus14",
            difficulty=0,
            num_anchors=12,
            n_workers=2,
            n_next_branches=4,
            chronic_start=30,
            chronic_end=60,
            seed=7,
        )
    )
    assert len(ds) == 12
    assert ds.num_actions == 50
    save_file = tmp_path / "cf.npz"
    ds.save(save_file)
    loaded = CounterfactualDataset.load(save_file)
    assert len(loaded) == 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphJEPAWorldModel(
        GraphJEPAConfig(
            encoder=GraphEncoderConfig(d_model=64, latent_dim=32, n_heads=4, n_layers=2),
            num_actions=50,
        )
    ).to(device)
    batch = loaded.sample_batch(batch_size=4, action_node_table=act_table, device=device)
    loss, met = compute_counterfactual_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    val = evaluate_counterfactual(model, loaded, act_table, device=device, batch_size=6, use_bf16=False)
    assert np.isfinite(val["val_cf/rho_mae"])
    assert np.isfinite(val["val_cf/mpc_top1_rho_gap"])
