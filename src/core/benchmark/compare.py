from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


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


def table(results):
    # TODO: Implement
    pass


def to_markdown(rows: list[dict[str, str | float | int]]) -> str:
    """Assuming a 'rows' format, as there is no current implementation"""

    if not rows:
        return ""

    headers = list(rows[0])

    if any(list(row) != headers for row in rows):
        raise ValueError("all rows must have the same keys in the same order")

    def cell(value: object) -> str:
        return str(value).replace("|", r"\|").replace("\n", "<br>")

    data = [[cell(row[header]) for header in headers] for row in rows]
    header_cells = [cell(header) for header in headers]

    widths = [
        max(len(header_cells[i]), *(len(row[i]) for row in data))
        for i in range(len(headers))
    ]

    def format_row(values: list[str]) -> str:
        padded = [value.ljust(width) for value, width in zip(values, widths)]
        return "| " + " | ".join(padded) + " |"

    seperator = "| " + " | ".join("-" * width for width in widths) + " |"

    return "\n".join(
        [format_row(header_cells), seperator, *(format_row(row) for row in data)]
    )


def plot(rows: list[dict[str, str | float | int]], out: str | Path):
    if not rows:
        raise ValueError("rows must not be empty")

    agents = [row["agent"] for row in rows]
    means = [row["mean_survival"] for row in rows]

    errors = [
        [
            cast(float, row["mean_survival"]) - cast(float, row["ci_low"])
            for row in rows
        ],
        [
            cast(float, row["ci_high"]) - cast(float, row["mean_survival"])
            for row in rows
        ],
    ]

    fig, ax = plt.subplots()
    _ = ax.errorbar(agents, means, yerr=errors, fmt="o", capsize=4)
    _ = ax.set_ylabel("Mean Survival")
    _ = ax.set_ylim(0, 1)
    _ = ax.set_title("Agent comparison")
    fig.tight_layout()
    fig.savefig(str(out))
    plt.close(fig)
