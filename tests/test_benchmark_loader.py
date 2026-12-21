from unittest.mock import Mock

import pytest

from core.benchmark.agents import DoNothingAgent
from core.benchmark.loader import load_agent

from unittest.mock import Mock

import pytest

from core.benchmark.agents import DoNothingAgent
from core.benchmark.loader import load_agent


def test_load_do_nothing_agent():
    env = Mock()

    factory = load_agent("do-nothing")
    agent = factory(env)

    assert isinstance(agent, DoNothingAgent)
    assert agent.action_space is env.action_space


def test_load_external_agent(tmp_path, monkeypatch):
    agent_file = tmp_path / "custom_agent.py"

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

    factory = load_agent(f"{agent_file}:make_agent")

    env = Mock()
    agent = factory(env)

    assert isinstance(agent, DoNothingAgent)
    assert agent.action_space is env.action_space


def test_load_agent_custom_factory_name(tmp_path):
    agent_file = tmp_path / "agent.py"

    agent_file.write_text(
        "from core.benchmark.agents import DoNothingAgent\n"
        "\n"
        "def create_agent(env):\n"
        "    return DoNothingAgent(env.action_space)\n",
        encoding="utf-8",
    )

    factory = load_agent(f"{agent_file}:create_agent")

    env = Mock()
    agent = factory(env)

    assert isinstance(agent, DoNothingAgent)
    assert agent.action_space is env.action_space


@pytest.mark.parametrize(
    "spec",
    ["", "agent.py", ":make_agent", "agent.py:"],
)
def test_invalid_agent_spec(spec):
    with pytest.raises(ValueError, match="Expected"):
        load_agent(spec)


def test_missing_agent_file(tmp_path):
    path = tmp_path / "missing.py"

    with pytest.raises(FileNotFoundError, match="Agent file not found"):
        load_agent(f"{path}:make_agent")


@pytest.mark.parametrize(
    "content",
    ["", "make_agent = 42\n"],
)
def test_invalid_agent_factory(tmp_path, content):
    path = tmp_path / "agent.py"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="not found or not callable"):
        load_agent(f"{path}:make_agent")


def test_unsupported_agent_file(tmp_path):
    path = tmp_path / "agent.txt"
    path.write_text("invalid agent", encoding="utf-8")

    with pytest.raises(ImportError, match="Cannot load agent module"):
        load_agent(f"{path}:make_agent")


def test_agent_import_error(tmp_path):
    path = tmp_path / "broken_agent.py"
    path.write_text(
        "raise RuntimeError('Agent initialization failed')\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Agent initialization failed"):
        load_agent(f"{path}:make_agent")