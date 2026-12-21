import argparse
from pathlib import Path

from core.benchmark.compare import load_results, plot, table, to_markdown


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare multiple agents and training seeds within the same benchmark version"
    )

    parser.add_argument(
        "results", nargs="+", type=Path, help="Paths to benchmark results JSON files"
    )

    parser.add_argument(
        "-p", "--plot", action="store_true", help="Optional flag for plot generation"
    )

    parser.add_argument(
        "-o", "--out", type=Path, help="Path for the plot PNG (required with --plot)"
    )

    args = parser.parse_args(argv)

    if args.plot and args.out is None:
        parser.error("--out is required when --plot is specified")

    if args.out is not None and not args.plot:
        parser.error("--out can only be used with --plot")

    return args


def main():
    args = parse_args()
    results = load_results(args.results)
    rows = table(results)
    print(to_markdown(rows))

    if args.plot:
        plot(rows, args.out)


if __name__ == "__main__":
    main()
