import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import BenchmarkConfig


def summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("Cannot summarize empty results")

    steps = [r["steps_survived"] for r in results]
    survival = [r["survival"] for r in results]
    decision_ms = [r["mean_decision_ms"] for r in results]

    total_steps = sum(steps)
    total_risk = sum(r["risk_steps"] for r in results)
    total_actions = sum(r["actions_taken"] for r in results)
    total_illegal = sum(r["illegal_actions"] for r in results)

    if total_steps == 0:
        raise ValueError("Cannot summarize episodes with zero total steps")

    return {
        "episodes": len(results),
        "full_episodes": sum(s == 1.0 for s in survival),
        "mean_survival": float(np.mean(survival)),
        "std_survival": float(np.std(survival)),
        "mean_steps_survived": total_steps / len(results),
        "total_risk_steps": total_risk,
        "risk_rate": total_risk / total_steps,
        "total_actions_taken": total_actions,
        "actions_per_episode": total_actions / len(results),
        "action_rate": total_actions / total_steps,
        "total_illegal_actions": total_illegal,
        "illegal_action_rate": total_illegal / total_actions if total_actions else 0.0,
        "mean_decision_ms": float(np.average(decision_ms, weights=steps)),
    }


def get_git_commit() -> str:
    """Return the current repository commit hash."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        text=True,
    ).strip()


def build_results(
    agent_name: str,
    config: BenchmarkConfig,
    episodes: list[dict],
) -> dict:
    """Combine episode metrics with benchmark and reproducibility metadata."""
    return {
        "agent": agent_name,
        "benchmark": config.name,
        "benchmark_file": config.source,
        "test_scenarios": list(config.test_scenarios),
        "env_seeds": list(config.env_seeds),
        "created": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
        "summary": summarize(episodes),
        "episodes": episodes,
    }


def save_results(results: dict, path: str | Path) -> None:
    """Save benchmark results as a formatted JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    content = json.dumps(
        results,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    path.write_text(content + "\n", encoding="utf-8")
