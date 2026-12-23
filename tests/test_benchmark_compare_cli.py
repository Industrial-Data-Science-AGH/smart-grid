from pathlib import Path

import pytest

from scripts.compare import parse_args


def test_parse_args_with_plot():
    args = parse_args(["a.json", "b.json", "--plot", "--out", "comparison.png"])

    assert args.results == [Path("a.json"), Path("b.json")]
    assert args.plot is True
    assert args.out == Path("comparison.png")


def test_parse_args_without_plot():
    args = parse_args(["a.json"])

    assert args.plot is False
    assert args.out is None


@pytest.mark.parametrize(
    "argv",
    [
        ["a.json", "--plot"],  # --plot needs --out
        ["a.json", "--out", "comparison.png"],  # --out needs --plot
    ],
)
def test_parse_args_rejects_invalid_plot_options(argv):
    with pytest.raises(SystemExit) as exc:
        parse_args(argv)

    assert exc.value.code == 2
