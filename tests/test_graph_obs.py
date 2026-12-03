"""Tests for dynamic Busbar Graph conversion and RL2Grid environment wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from core.envs import (
    ACTION_NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    GridGraph,
    RL2GridEnvConfig,
    RL2GridGraphEnv,
    collate_graphs,
)


@pytest.fixture(scope="module")
def bus14_env() -> RL2GridGraphEnv:
    env = RL2GridGraphEnv(RL2GridEnvConfig(env_id="bus14", difficulty=0, seed=42, with_forecast=True))
    yield env
    env.close()


def test_bus14_initial_graph_shapes_and_finiteness(bus14_env: RL2GridGraphEnv) -> None:
    graph, info = bus14_env.reset(seed=42)

    assert bus14_env.n_nodes == 28  # 14 substations x 2 busbars
    assert bus14_env.num_actions == 50
    assert graph.node_features.shape == (28, NODE_FEATURE_DIM)
    assert graph.edge_features.shape == (28, 28, EDGE_FEATURE_DIM)
    assert graph.edge_mask.shape == (28, 28)
    assert graph.node_mask.shape == (28,)
    assert np.all(np.isfinite(graph.node_features))
    assert np.all(np.isfinite(graph.edge_features))
    assert graph.max_rho > 0.0
    assert info["max_rho"] == pytest.approx(graph.max_rho)

    # All Bus-1 nodes (even indices) should be active initially; all Bus-2 nodes (odd) inactive
    assert np.all(graph.node_features[0::2, 0] == 1.0)
    assert np.all(graph.node_features[1::2, 0] == 0.0)
    # Sibling busbar edges (2s <-> 2s+1) must be present for all 14 substations
    for s in range(14):
        assert graph.edge_mask[2 * s, 2 * s + 1]
        assert graph.edge_mask[2 * s + 1, 2 * s]
        assert graph.edge_features[2 * s, 2 * s + 1, 1] == 1.0


def test_bus_splitting_dynamically_updates_busbar_graph(bus14_env: RL2GridGraphEnv) -> None:
    graph_before, _ = bus14_env.reset(seed=42)

    # Find a bus-splitting action (change_bus_vect) in the bus14 action list
    split_action_id = None
    for aid in range(1, bus14_env.num_actions):
        act = bus14_env.get_action(aid)
        if np.any(act.change_bus):
            split_action_id = aid
            break

    assert split_action_id is not None, "Expected at least one bus-splitting action in bus14"

    graph_after, reward, done, info = bus14_env.step(split_action_id)
    assert np.isfinite(reward)
    assert not info["is_illegal"]
    if not done:
        # At least one Bus-2 node must now be active and edges must have rewired dynamically
        assert np.any(graph_after.node_features[1::2, 0] == 1.0)
        assert not np.array_equal(graph_before.edge_mask, graph_after.edge_mask)


def test_action_node_table_encodes_graph_impact(bus14_env: RL2GridGraphEnv) -> None:
    table = bus14_env.action_node_table
    assert table.shape == (bus14_env.num_actions, 28, ACTION_NODE_FEATURE_DIM)
    assert np.all(np.isfinite(table))

    # Action 0 (do nothing) must have zero impact everywhere
    assert np.all(table[0] == 0.0)
    # Non-trivial actions must mark at least one impacted substation
    non_zero_counts = (table[1:, :, 0].sum(axis=1) > 0).sum()
    assert non_zero_counts == bus14_env.num_actions - 1


def test_simulate_action_does_not_mutate_env(bus14_env: RL2GridGraphEnv) -> None:
    graph0, _ = bus14_env.reset(seed=42)
    step_before = bus14_env.g2op_env.nb_time_step

    sim_graph, sim_reward, sim_done = bus14_env.simulate_action(0)
    assert bus14_env.g2op_env.nb_time_step == step_before
    assert np.isfinite(sim_reward)
    if not sim_done:
        assert sim_graph is not None
        assert sim_graph.node_features.shape == graph0.node_features.shape


def test_collate_graphs_pads_heterogeneous_grid_sizes(bus14_env: RL2GridGraphEnv) -> None:
    g14, _ = bus14_env.reset(seed=42)
    # Synthetic 72-node graph (bus36 size)
    g36 = GridGraph(
        node_features=np.zeros((72, NODE_FEATURE_DIM), dtype=np.float32),
        edge_features=np.zeros((72, 72, EDGE_FEATURE_DIM), dtype=np.float32),
        edge_mask=np.zeros((72, 72), dtype=bool),
        node_mask=np.ones((72,), dtype=bool),
        max_rho=0.5,
        overload_frac=0.0,
    )
    batch = collate_graphs([g14, g36])
    assert batch["node_features"].shape == (2, 72, NODE_FEATURE_DIM)
    assert batch["edge_features"].shape == (2, 72, 72, EDGE_FEATURE_DIM)
    assert batch["node_mask"][0, :28].all()
    assert (~batch["node_mask"][0, 28:]).all()
    assert batch["node_mask"][1].all()
