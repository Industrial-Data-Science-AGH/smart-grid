from typing import cast

import numpy as np


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for the mean"""
    samples = np.array(values, dtype=float)

    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    if not np.all(np.isfinite(samples)):
        raise ValueError("values must contain only finite numbers")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)

    for i in range(n_resamples):
        resample = rng.choice(samples, size=samples.size, replace=True)
        means[i] = resample.mean()

    tail = (1 - confidence_level) / 2

    quantiles = np.quantile(means, [tail, 1.0 - tail])
    low, high = float(cast(np.float64, quantiles[0])), float(
        cast(np.float64, quantiles[1])
    )

    return low, high
