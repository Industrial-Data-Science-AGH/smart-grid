import pytest

from core.benchmark.results import summarize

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