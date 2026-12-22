"""Freeze both scenario lists from a local Grid2Op chronics directory.

Start with empty train_scenarios and test_scenarios in a new JSON file, then run e.g.
python scripts/make_split.py benchmark/new.json ~/data_grid2op/l2rpn_case14_sandbox/chronics
"""

import argparse
import json
import random
from pathlib import Path


def freeze_split(config: Path, chronics: Path, count: int | None = None, seed: int = 42) -> None:
    data = json.loads(config.read_text(encoding="utf-8"))
    if data.get("test_scenarios", []) != [] or data.get("train_scenarios", []) != []:
        raise ValueError(f"{config} already has a frozen split")

    scenarios = sorted(p.name for p in chronics.iterdir() if p.is_dir())
    if count is None:
        count = max(1, round(len(scenarios) / 10))
    if not 0 < count < len(scenarios):
        raise ValueError("Both train and test must have at least one scenario")

    data["split_seed"] = seed
    # If test scores don't reflect training gains, compare do-nothing survival
    # across both splits to check for a difficulty mismatch before revising the benchmark.
    data["test_scenarios"] = sorted(random.Random(seed).sample(scenarios, count))
    data["train_scenarios"] = sorted(set(scenarios) - set(data["test_scenarios"]))
    config.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("chronics", type=Path)
    parser.add_argument("--count", type=int, help="Test scenarios (default: 10%%, at least one)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        freeze_split(args.config, args.chronics, args.count, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
