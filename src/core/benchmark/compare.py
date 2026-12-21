import json
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def load_results(paths: list[Path]) -> list[dict[str, float]]:
    """Load benchmark results from JSON files."""
    results: list[dict[str, Any]] = []
    fields = ("benchmark", "test_scenarios", "env_seeds")

    if not paths:
        raise ValueError("Paths must not be empty")

    for path in paths:
        with open(path, "r") as f:
            result = json.load(f)

        if results:
            reference = results[0]
            differing = [
                field for field in fields if result.get(field) != reference.get(field)
            ]

            if differing:
                raise ValueError(
                    f"{path} has differing benchmark metadata: \n{', '.join(differing)}"
                )

        results.append(result)

    return results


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
    low, high = (
        float(cast(np.float64, quantiles[0])),
        float(cast(np.float64, quantiles[1])),
    )

    return low, high


def table(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Take a list of benchmark results and return a list of rows ready to display as a table
    with fields: Mean Survival, 95% CI, Full Episodes, Steps at risk, Actions / Episode, ms / decision
    Args:
        results: list of benchmark results
    Returns:
        rows: list of dicts with keys: agent, mean_survival, ci_low, ci_high, full_episodes, steps_at_risk, actions_per_episode, ms_per_decision
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, str | float | int]] = []
    for result in results:
        agent = result.get("agent")
        if not isinstance(agent, str) or not agent:
            raise ValueError("Each result must include a non-empty agent")
        groups["agent"].append(result)

        rows: list[dict[str, Any]] = []

        for agent, runs in sorted(groups.items()):
            episodes = [episode for run in runs for episode in run.get("episodes", [])]

            if not episodes:
                raise ValueError(f"{agent} has no episode results")

            # average run means so each input result contributes equally
            run_mean_survivals = [
                float(run["summary"]["mean_survival"]) for run in runs
            ]

            total_steps = sum(int(ep["steps_survived"]) for ep in episodes)
            total_actions: int = sum(int(ep["actions_taken"]) for ep in episodes)

            ci_low, ci_high = bootstrap_ci([float(ep["survival"]) for ep in episodes])

            rows.append(
                {
                    "agent": agent,
                    "runs": len(runs),
                    "mean_survival": float(np.mean(run_mean_survivals)),
                    "survival_std_across_training_seeds": (
                        float(np.std(run_mean_survivals, ddof=1))
                        if len(run_mean_survivals) > 1
                        else None
                    ),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "full_episodes": sum(
                        float(ep["survival"]) == 1.0 for ep in episodes
                    ),
                    "steps_at_risk": sum(int(ep["risk_steps"]) for ep in episodes),
                    "actions_per_episode": total_actions / len(episodes),
                    "ms_per_decision": (
                        sum(
                            float(ep["mean_decision_ms"]) * int(ep["steps_survived"])
                            for ep in episodes
                        )
                        / total_steps
                        if total_steps
                        else 0.0
                    ),
                }
            )

    return rows


def to_markdown(rows: list[dict[str, str | float | int]]) -> str:
    """Convert the rows list of dicts to a markdown table"""

    if not rows:
        return ""

    headers = list(rows[0])

    if any(list(row) != headers for row in rows):
        raise ValueError("all rows must have the same keys in the same order")

    def cell(header: str, value: object) -> str:
        if value is None:
            text = "n/a"
        elif header in {
            "mean_survival",
            "ci_low",
            "ci_high",
            "survival_std_across_training_seeds",
        }:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{header} must be numeric")
            text = f"{value:.1%}"
        elif header in {"full_episodes", "steps_at_risk"}:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{header} must be numeric")
            text = f"{value:,.0f}"
        elif header in {"actions_per_episode", "ms_per_decision"}:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{header} must be numeric")
            text = f"{value:.2f}"
        else:
            text = str(value)

        return text.replace("|", r"\|").replace("\n", "<br>")

    data = [[cell(header, row[header]) for header in headers] for row in rows]
    header_cells = [cell(header, header) for header in headers]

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
