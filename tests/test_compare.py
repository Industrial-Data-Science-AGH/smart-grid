import pytest

from core.benchmark.compare import bootstrap_ci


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
