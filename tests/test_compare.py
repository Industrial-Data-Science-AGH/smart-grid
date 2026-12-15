from pathlib import Path

import pytest

from core.benchmark.compare import bootstrap_ci, plot, to_markdown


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
