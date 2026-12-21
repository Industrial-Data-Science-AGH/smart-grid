from unittest.mock import Mock, patch

import numpy as np
import pytest

from core.benchmark.evaluate import run_episode

@pytest.fixture
def env():
    environment = Mock()
    environment.max_episode_duration.return_value = 10
    environment.action_space.return_value = Mock()

    return environment

def make_observation(rho):
    observation = Mock()
    observation.rho = np.array(rho)
    return observation

def test_run_episode(env):
    agent = Mock()

    obs0 = make_observation([0.5, 0.7])
    obs1 = make_observation([0.8, 0.96])
    obs2 = make_observation([0.6, 0.7])
    obs3 = make_observation([1.1, 0.9])
    obs4 = make_observation([0.5, 0.6])

    env.reset.return_value = obs0
    env.step.side_effect = [
        (obs1, 0.0, False, {"is_illegal": False}),
        (obs2, 0.0, False, {"is_illegal": True}),
        (obs3, 0.0, False, {"is_illegal": False}),
        (obs4, 0.0, True, {"is_illegal": False}),
    ]

    do_nothing = env.action_space.return_value

    action1 = Mock()
    action2 = Mock()
    action3 = Mock()

    with patch(
        "core.benchmark.evaluate.timed_act",
        side_effect=[
            (action1, 1.0),
            (action2, 2.0),
            (do_nothing, 3.0),
            (action3, 4.0),
        ],
    ):
        result = run_episode(env, agent, "0002", 42)


    env.set_id.assert_called_once_with("0002")
    env.seed.assert_called_once_with(42)
    env.reset.assert_called_once()
    agent.reset.assert_called_once_with(obs0)

    assert env.step.call_count == 4

    assert result["scenario"] == "0002"
    assert result["env_seed"] == 42
    assert result["steps_survived"] == 4
    assert result["max_steps"] == 10
    assert result["survival"] == 0.4
    assert result["risk_steps"] == 2
    assert result["actions_taken"] == 3
    assert result["illegal_actions"] == 1
    assert result["mean_decision_ms"] == 2.5

def test_run_episode_without_agent_reset(env):
    agent = Mock(spec=["act"])
    observation = make_observation([0.5, 0.7])

    env.reset.return_value = observation
    env.step.return_value = (
        observation,
        0.0,
        True,
        {"is_illegal": False},
    )

    agent.act.return_value = env.action_space.return_value

    result = run_episode(env, agent, "0002", 42)

    agent.act.assert_called_once_with(observation)
    assert result["steps_survived"] == 1
    assert result["actions_taken"] == 0
    assert result["illegal_actions"] == 0
    assert result["risk_steps"] == 0