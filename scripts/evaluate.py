import argparse
from pathlib import Path

from core.benchmark.config import load_config
from core.benchmark.evaluate import evaluate
from core.benchmark.loader import load_agent
from core.benchmark.results import build_results, save_results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for benchmark evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a Grid2Op agent on a frozen benchmark."
    )

    parser.add_argument(
        "--agent",
        required=True,
        help="Agent specification: do-nothing or path/to/agent.py:make_agent",
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Agent name stored in the evaluation results.",
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to the benchmark configuration JSON file.",
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for the evaluation results JSON file.",
    )

    return parser.parse_args()


def main() -> None:
    """Run benchmark evaluation and save the results."""
    args = parse_args()

    config = load_config(args.benchmark)
    make_agent = load_agent(args.agent)

    episodes = evaluate(make_agent, config)

    results = build_results(args.name, config, episodes)
    save_results(results, args.out)

    print(f"Agent: {args.name}")
    print(f"Benchmark: {config.name}")
    print(f"Episodes: {len(episodes)}")
    print(f"Mean survival: {results['summary']['mean_survival']:.2%}")
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()