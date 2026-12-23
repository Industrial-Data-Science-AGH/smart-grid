from unittest.mock import Mock, patch

import numpy as np
import pytest

from core.benchmark.agents import DoNothingAgent, PolicyAgent, timed_act
from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.env import make_env


@pytest.fixture(scope="module")
def env():
    pytest.importorskip("grid2op")
    pytest.importorskip("lightsim2grid")

    config = load_config(DEFAULT_CONFIG.with_name("bus14-stressed-ci.json"))

    with make_env("test", config) as environment:
        yield environment


@pytest.fixture
def observation(env):
    return env.reset()


def test_do_nothing_agent():
    action_space = Mock()
    observation = Mock()

    agent = DoNothingAgent(action_space)
    action = agent.act(observation)

    action_space.assert_called_once_with({})
    assert action is action_space.return_value


def test_timed_act():
    agent = Mock()
    observation = Mock()

    with patch(
        "core.benchmark.agents.perf_counter_ns",
        side_effect=[1_000_000, 3_500_000],
    ):
        action, elapsed_ms = timed_act(agent, observation)

    agent.act.assert_called_once_with(observation)
    assert action is agent.act.return_value
    assert elapsed_ms == 2.5


def test_do_nothing_agent_with_grid2op(env):
    agent = DoNothingAgent(env.action_space)
    observation = env.reset()

    action = agent.act(observation)

    assert action == env.action_space({})


def test_policy_agent_idle_threshold(env):
    policy = Mock()

    agent = PolicyAgent(
        policy=policy,
        observation_space=env.observation_space,
        action_space=env.action_space,
        idle_threshold=0.95,
    )

    observation = Mock()
    observation.rho = np.array([0.6, 0.8, 0.75, 0.92])

    action = agent.act(observation)

    policy.assert_not_called()
    assert action == env.action_space({})


def test_policy_agent_threshold_boundary(env):
    observation = env.reset()
    policy = Mock(return_value=3)

    agent = PolicyAgent(
        policy=policy,
        observation_space=env.observation_space,
        action_space=env.action_space,
        idle_threshold=float(observation.rho.max()),
    )

    action = agent.act(observation)

    policy.assert_called_once()
    assert action == agent.act_converter.from_gym(3)


def test_policy_agent_without_normalization(env):
    observation = env.reset()
    policy = Mock(return_value=3)

    agent = PolicyAgent(
        policy=policy,
        observation_space=env.observation_space,
        action_space=env.action_space,
        obs_attrs=("rho",),
    )

    agent.act(observation)

    policy.assert_called_once()

    actual = policy.call_args.args[0]
    np.testing.assert_allclose(actual, observation.rho)


def test_policy_agent_with_normalization(env):
    observation = env.reset()
    policy = Mock(return_value=3)

    n = observation.rho.size

    obs_mean = np.arange(n, dtype=float)
    obs_std = np.arange(1, n + 1, dtype=float)
    obs_var = obs_std**2

    agent = PolicyAgent(
        policy=policy,
        observation_space=env.observation_space,
        action_space=env.action_space,
        obs_attrs=("rho",),
        obs_mean=obs_mean,
        obs_var=obs_var,
    )

    agent.act(observation)

    policy.assert_called_once()

    actual = policy.call_args.args[0]
    expected = (observation.rho - obs_mean) / obs_std

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "obs_mean, obs_var, error",
    [
        (np.zeros(20), None, "provided together"),
        (None, np.ones(20), "provided together"),
        (np.zeros(19), np.ones(20), "shape"),
        (np.zeros(20), np.ones(19), "shape"),
        (np.full(20, np.inf), np.ones(20), "finite"),
        (np.zeros(20), np.full(20, np.inf), "finite"),
        (np.full(20, np.nan), np.ones(20), "finite"),
        (np.zeros(20), np.full(20, np.nan), "finite"),
        (np.zeros(20), np.full(20, -1.0), "negative"),
    ],
)
def test_invalid_normalization(env, obs_mean, obs_var, error):
    with pytest.raises(ValueError, match=error):
        PolicyAgent(
            policy=Mock(),
            observation_space=env.observation_space,
            action_space=env.action_space,
            obs_attrs=("rho",),
            obs_mean=obs_mean,
            obs_var=obs_var,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, np.inf, -np.inf, np.nan],
)
def test_invalid_idle_threshold(env, threshold):
    with pytest.raises(ValueError, match="idle_threshold"):
        PolicyAgent(
            policy=Mock(),
            observation_space=env.observation_space,
            action_space=env.action_space,
            idle_threshold=threshold,
        )


def test_zero_variance(env):
    observation = env.reset()
    policy = Mock(return_value=3)

    agent = PolicyAgent(
        policy=policy,
        observation_space=env.observation_space,
        action_space=env.action_space,
        obs_attrs=("rho",),
        obs_mean=observation.rho.copy(),
        obs_var=np.zeros_like(observation.rho),
    )

    agent.act(observation)

    actual = policy.call_args.args[0]

    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, np.zeros_like(observation.rho))
