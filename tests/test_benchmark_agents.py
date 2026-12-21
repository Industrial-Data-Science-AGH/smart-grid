import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.env import make_env
from unittest.mock import Mock, patch
from core.benchmark.agents import DoNothingAgent, timed_act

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


def test_do_nothing_agent_with_grid2op():
    pytest.importorskip("grid2op")
    pytest.importorskip("lightsim2grid")

    config = load_config(DEFAULT_CONFIG.with_name("bus14-stressed-ci.json"))

    with make_env("test", config) as env:
        agent = DoNothingAgent(env.action_space)
        observation = env.reset()

        action = agent.act(observation)

        assert action == env.action_space({})
