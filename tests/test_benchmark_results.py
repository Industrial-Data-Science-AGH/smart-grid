import json
from datetime import datetime
from unittest.mock import patch

import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.results import build_results, save_results, summarize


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
    assert summary["full_episodes"] == 0
    assert summary["actions_per_episode"] == pytest.approx(10.0)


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
    assert summary["full_episodes"] == 1
    assert summary["actions_per_episode"] == 0.0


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


@pytest.fixture
def episodes():
    return [
        {
            "scenario": "0002",
            "env_seed": 0,
            "steps_survived": 32,
            "max_steps": 32,
            "survival": 1.0,
            "risk_steps": 0,
            "actions_taken": 0,
            "illegal_actions": 0,
            "mean_decision_ms": 0.5,
        },
    ]


def test_build_results(episodes):
    config = load_config(DEFAULT_CONFIG.with_name("bus14-stressed-ci.json"))

    with patch("core.benchmark.results.get_git_commit", return_value="abc123"):
        results = build_results("do-nothing", config, episodes)

    assert results["agent"] == "do-nothing"
    assert results["benchmark"] == config.name
    assert results["benchmark_file"] == config.source
    assert results["test_scenarios"] == list(config.test_scenarios)
    assert results["env_seeds"] == list(config.env_seeds)
    assert results["git_commit"] == "abc123"
    assert results["episodes"] == episodes
    assert results["summary"] == summarize(episodes)

    created = datetime.fromisoformat(results["created"])
    assert created.tzinfo is not None


def test_save_results(tmp_path, episodes):
    path = tmp_path / "benchmark" / "results" / "do-nothing.json"

    results = {
        "agent": "do-nothing",
        "summary": summarize(episodes),
        "episodes": episodes,
    }

    save_results(results, path)

    assert path.is_file()

    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert loaded == results


def test_save_results_rejects_nan(tmp_path):
    path = tmp_path / "results.json"

    with pytest.raises(ValueError):
        save_results({"survival": float("nan")}, path)
