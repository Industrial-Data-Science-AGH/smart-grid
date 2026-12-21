import json
from pathlib import Path

import pytest

from core.benchmark import compare
from core.benchmark.compare import bootstrap_ci, load_results, plot, to_markdown


def write_result(path, **overrides):
    result = {
        "benchmark": "bench-a",
        "test_scenarios": ["0001", "0002"],
        "env_seeds": [0],
    }

    result.update(overrides)
    path.write_text(json.dumps(result))


def test_load_results_accepts_matching_metadata(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    write_result(first)
    write_result(second)

    results = load_results([first, second])

    assert len(results) == 2
    assert results[0]["benchmark"] == results[1]["benchmark"]


@pytest.mark.parametrize(
    "field,different_value",
    [("benchmark", "bench-b"), ("test_scenarios", ["0003"]), ("env_seeds", [1])],
)
def test_load_results_rejects_mismatched_metadata(tmp_path, field, different_value):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    write_result(first)
    write_result(second, **{field: different_value})

    with pytest.raises(ValueError, match=field):
        load_results([first, second])


def test_bootstrap_ci_is_reproducible_with_seed():
    values = [0.2, 0.5, 0.7, 1.0]

    first = bootstrap_ci(values, n_resamples=500, seed=123)
    second = bootstrap_ci(values, n_resamples=500, seed=123)

    assert first == second
    assert first[0] <= first[1]


def test_bootstrap_ci_rejects_empty_values():
    with pytest.raises(ValueError, match="non-empty"):
        _ = bootstrap_ci([])


def test_bootstrap_ci_rejects_invalid_confidence_level():
    with pytest.raises(ValueError, match="confidence_level"):
        _ = bootstrap_ci([0.5, 1.0], confidence_level=1.0)


def test_bootstrap_ci_returns_ordered_interval():
    low, high = bootstrap_ci([0.1, 0.5, 0.9])

    assert 0.0 <= low <= high <= 1.0


def test_table_row_output(monkeypatch):
    calls = []

    def fake_bootstrap_ci(values):
        calls.append(values)
        return 0.15, 0.45

    monkeypatch.setattr(compare, "bootstrap_ci", fake_bootstrap_ci)
    results = [
        {
            "agent": "agent-a",
            "summary": {
                "mean_survival": 0.3,
                "full_episodes": 1,
                "total_risk_steps": 12,
                "actions_per_episode": 2.5,
                "mean_decision_ms": 4.2,
            },
            "episodes": [{"survival": 0.2}, {"survival": 0.4}],
        }
    ]

    assert compare.table(results) == [
        {
            "agent": "agent-a",
            "mean_survival": 0.3,
            "ci_low": 0.15,
            "ci_high": 0.45,
            "full_episodes": 1,
            "steps_at_risk": 12,
            "actions_per_episode": 2.5,
            "ms_per_decision": 4.2,
        }
    ]
    assert calls == [[0.2, 0.4]]


def test_to_markdown_formatting():
    rows = [
        {
            "agent": "heuristic",
            "mean_survival": 0.756,
            "ci_low": 0.681,
            "ci_high": 0.829,
            "full_episodes": 8,
            "steps_at_risk": 42,
            "actions_per_episode": 12.1,
            "ms_per_decision": 2.3,
        }
    ]

    actual = to_markdown(rows)

    expected = """| agent     | mean_survival | ci_low | ci_high | full_episodes | steps_at_risk | actions_per_episode | ms_per_decision |
| --------- | ------------- | ------ | ------- | ------------- | ------------- | ------------------- | --------------- |
| heuristic | 0.756         | 0.681  | 0.829   | 8             | 42            | 12.1                | 2.3             |"""

    assert actual == expected


def test_plot_creates_png(tmp_path: Path):
    out = tmp_path / "comparison.png"

    rows = [
        {
            "agent": "heuristic",
            "mean_survival": 0.756,
            "ci_low": 0.681,
            "ci_high": 0.829,
            "full_episodes": 8,
            "steps_at_risk": 42,
            "actions_per_episode": 12.1,
            "ms_per_decision": 2.3,
        }
    ]

    plot(rows, out)

    assert out.exists()
    assert out.stat().st_size > 0
