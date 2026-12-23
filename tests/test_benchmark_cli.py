import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from core.benchmark.config import DEFAULT_CONFIG

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
CI_CONFIG = DEFAULT_CONFIG.with_name("bus14-stressed-ci.json")


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_cli_help(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "--help")

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--agent" in output
    assert "--name" in output
    assert "--benchmark" in output
    assert "--out" in output


@pytest.mark.parametrize(
    "args, missing",
    [
        (["--name", "baseline", "--out", "results.json"], "--agent"),
        (["--agent", "do-nothing", "--out", "results.json"], "--name"),
        (["--agent", "do-nothing", "--name", "baseline"], "--out"),
    ],
)
def test_cli_missing_arguments(monkeypatch, capsys, args, missing):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, *args)

    assert exc.value.code == 2

    error = capsys.readouterr().err
    assert missing in error


def test_cli_default_benchmark(monkeypatch, tmp_path):
    output = tmp_path / "results.json"

    with (
        patch("core.benchmark.config.load_config") as mock_config,
        patch("core.benchmark.loader.load_agent") as mock_loader,
        patch("core.benchmark.evaluate.evaluate") as mock_evaluate,
        patch("core.benchmark.results.build_results") as mock_build,
        patch("core.benchmark.results.save_results") as mock_save,
    ):
        mock_build.return_value = {"summary": {"mean_survival": 1.0}}

        run_cli(
            monkeypatch,
            "--agent",
            "do-nothing",
            "--name",
            "baseline",
            "--out",
            str(output),
        )

    mock_config.assert_called_once_with(None)
    mock_loader.assert_called_once_with("do-nothing")

    mock_evaluate.assert_called_once_with(
        mock_loader.return_value,
        mock_config.return_value,
    )

    mock_build.assert_called_once_with(
        "baseline",
        mock_config.return_value,
        mock_evaluate.return_value,
    )

    mock_save.assert_called_once_with(mock_build.return_value, output)


def test_cli_do_nothing(monkeypatch, tmp_path):
    pytest.importorskip("grid2op")
    pytest.importorskip("lightsim2grid")

    output = tmp_path / "results" / "do-nothing.json"

    run_cli(
        monkeypatch,
        "--agent",
        "do-nothing",
        "--name",
        "do-nothing",
        "--benchmark",
        str(CI_CONFIG),
        "--out",
        str(output),
    )

    assert output.is_file()

    results = json.loads(output.read_text(encoding="utf-8"))

    assert results["agent"] == "do-nothing"
    assert results["benchmark"] == "bus14-stressed-ci-v1"
    assert results["benchmark_file"] == str(CI_CONFIG.resolve())
    assert results["test_scenarios"] == ["0002"]
    assert results["env_seeds"] == [0]
    assert results["git_commit"]
    assert results["created"]

    assert len(results["episodes"]) == 1
    assert results["summary"]["episodes"] == 1
    assert results["summary"]["total_actions_taken"] == 0
    assert results["summary"]["total_illegal_actions"] == 0


def test_cli_external_agent(monkeypatch, tmp_path):
    pytest.importorskip("grid2op")
    pytest.importorskip("lightsim2grid")

    agent_file = tmp_path / "custom_agent.py"
    output = tmp_path / "results.json"

    agent_file.write_text(
        "from core.benchmark.agents import DoNothingAgent\n"
        "\n"
        "def make_agent(env):\n"
        "    return DoNothingAgent(env.action_space)\n",
        encoding="utf-8",
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    run_cli(
        monkeypatch,
        "--agent",
        f"{agent_file}:make_agent",
        "--name",
        "custom-agent",
        "--benchmark",
        str(CI_CONFIG),
        "--out",
        str(output),
    )

    assert output.is_file()

    results = json.loads(output.read_text(encoding="utf-8"))

    assert results["agent"] == "custom-agent"
    assert len(results["episodes"]) == 1
    assert results["summary"]["total_actions_taken"] == 0
