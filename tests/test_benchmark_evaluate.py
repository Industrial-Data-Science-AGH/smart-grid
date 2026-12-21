from unittest.mock import Mock, patch, call

import numpy as np
import pytest

from core.benchmark.evaluate import evaluate, run_episode, summarize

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

def test_evaluate():
    config = Mock()
    config.test_scenarios = ("0001", "0002")
    config.env_seeds = (0, 42)

    env = Mock()
    agent = Mock()
    make_agent = Mock(return_value=agent)

    with (
        patch("core.benchmark.evaluate.make_env") as mock_make_env,
        patch("core.benchmark.evaluate.run_episode") as mock_run_episode,
    ):
        mock_make_env.return_value.__enter__.return_value = env

        mock_run_episode.side_effect = [
            {"steps_survived": 10},
            {"steps_survived": 20},
            {"steps_survived": 30},
            {"steps_survived": 40},
        ]

        results = evaluate(make_agent, config)

    mock_make_env.assert_called_once_with("test", config)
    make_agent.assert_called_once_with(env)

    assert mock_run_episode.call_args_list == [
        call(env, agent, "0001", 0),
        call(env, agent, "0001", 42),
        call(env, agent, "0002", 0),
        call(env, agent, "0002", 42),
    ]

    assert results == [
        {"steps_survived": 10},
        {"steps_survived": 20},
        {"steps_survived": 30},
        {"steps_survived": 40},
    ]

    mock_make_env.return_value.__exit__.assert_called_once()

    def test_summarize():
        results = [
            {
                "steps_survived": 20,
                "survival": 0.2,
                "risk_steps": 5,
                "actions_taken": 4,
                "illegal_actions": 1,
                "mean_decision_ms": 5.0,
            },
            {
                "steps_survived": 80,
                "survival": 0.8,
                "risk_steps": 10,
                "actions_taken": 16,
                "illegal_actions": 1,
                "mean_decision_ms": 10.0,
            },
        ]

        summary = summarize(results)

        assert summary["episodes"] == 2
        assert summary["mean_survival"] == pytest.approx(0.5)
        assert summary["std_survival"] == pytest.approx(0.3)
        assert summary["mean_steps_survived"] == pytest.approx(50.0)
        assert summary["total_risk_steps"] == 15
        assert summary["risk_rate"] == pytest.approx(0.15)
        assert summary["total_actions_taken"] == 20
        assert summary["action_rate"] == pytest.approx(0.2)
        assert summary["total_illegal_actions"] == 2
        assert summary["illegal_action_rate"] == pytest.approx(0.1)
        assert summary["mean_decision_ms"] == pytest.approx(9.0)


    def test_summarize_do_nothing():
        results = [
            {
                "steps_survived": 100,
                "survival": 1.0,
                "risk_steps": 0,
                "actions_taken": 0,
                "illegal_actions": 0,
                "mean_decision_ms": 0.5,
            },
        ]

        summary = summarize(results)

        assert summary["episodes"] == 1
        assert summary["mean_survival"] == pytest.approx(1.0)
        assert summary["std_survival"] == pytest.approx(0.0)
        assert summary["mean_steps_survived"] == pytest.approx(100.0)
        assert summary["risk_rate"] == 0.0
        assert summary["action_rate"] == 0.0
        assert summary["illegal_action_rate"] == 0.0
        assert summary["mean_decision_ms"] == pytest.approx(0.5)


    def test_summarize_empty_results():
        with pytest.raises(ValueError, match="empty results"):
            summarize([])


    def test_summarize_zero_steps():
        results = [
            {
                "steps_survived": 0,
                "survival": 0.0,
                "risk_steps": 0,
                "actions_taken": 0,
                "illegal_actions": 0,
                "mean_decision_ms": 0.0,
            },
        ]

        with pytest.raises(ValueError, match="zero total steps"):
            summarize(results)