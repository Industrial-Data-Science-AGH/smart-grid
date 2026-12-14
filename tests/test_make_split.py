import json

import pytest

from scripts.make_split import freeze_split


def test_freeze_split(tmp_path):
    config = tmp_path / "benchmark.json"
    config.write_text('{"name": "demo", "test_scenarios": []}')
    for name in ("0002", "0000", "0001"):
        (tmp_path / name).mkdir()

    freeze_split(config, tmp_path, count=1, seed=42)
    frozen = config.read_text()
    assert json.loads(frozen) == {
        "name": "demo",
        "split_seed": 42,
        "test_scenarios": ["0002"],
        "train_scenarios": ["0000", "0001"],
    }

    with pytest.raises(ValueError, match="frozen"):
        freeze_split(config, tmp_path, count=2, seed=123)
    assert config.read_text() == frozen


def test_default_split_covers_every_scenario_once(tmp_path):
    config = tmp_path / "benchmark.json"
    config.write_text('{"train_scenarios": [], "test_scenarios": []}')
    scenarios = {f"{i:04d}" for i in range(20)}
    for name in scenarios:
        (tmp_path / name).mkdir()

    freeze_split(config, tmp_path)
    data = json.loads(config.read_text())
    assert len(data["test_scenarios"]) == 2
    assert sorted(data["train_scenarios"] + data["test_scenarios"]) == sorted(scenarios)


def test_refuse_to_overwrite_training_list(tmp_path):
    config = tmp_path / "benchmark.json"
    config.write_text('{"train_scenarios": ["0000"], "test_scenarios": []}')
    with pytest.raises(ValueError, match="frozen"):
        freeze_split(config, tmp_path, count=1, seed=42)


@pytest.mark.parametrize("count", [0, 2])
def test_split_requires_both_sets(tmp_path, count):
    config = tmp_path / "benchmark.json"
    config.write_text('{"test_scenarios": []}')
    for name in ("0000", "0001"):
        (tmp_path / name).mkdir()
    with pytest.raises(ValueError, match="train and test"):
        freeze_split(config, tmp_path, count=count, seed=42)
