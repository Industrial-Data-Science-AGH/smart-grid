import json
from dataclasses import replace

import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config

CI_CONFIG = DEFAULT_CONFIG.with_name("bus14-stressed-ci.json")


def test_config_precedence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SMARTGRID_BENCHMARK", raising=False)
    full = load_config()
    assert not full.test_data
    assert len(full.test_scenarios) == 100
    assert len(full.train_scenarios) == 904
    assert full.split_seed == 42
    assert full.env_seeds == (0,)
    assert full.source == str(DEFAULT_CONFIG)

    monkeypatch.setenv("SMARTGRID_BENCHMARK", str(CI_CONFIG))
    ci = load_config()
    assert ci.test_data
    assert ci.source == str(CI_CONFIG)
    assert ci.test_scenarios == ("0002",)
    assert ci.train_scenarios == ("0000", "0001")
    assert ci.thermal_limit_scale == full.thermal_limit_scale == 0.85
    assert load_config(DEFAULT_CONFIG) == full
    (tmp_path / "custom.json").write_bytes(CI_CONFIG.read_bytes())
    assert load_config("custom.json").source == str((tmp_path / "custom.json").resolve())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("episode_steps", 0),
        ("episode_steps", 1.5),
        ("episode_steps", True),
        ("thermal_limit_scale", -1),
        ("thermal_limit_scale", True),
        ("thermal_limit_scale", float("inf")),
    ],
)
def test_invalid_settings_on_direct_construction(key, value):
    with pytest.raises(ValueError, match=key):
        replace(load_config(CI_CONFIG), **{key: value})


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("test_scenarios", [], "test_scenarios"),
        ("test_scenarios", ["0002", "0002"], "test_scenarios"),
        ("test_scenarios", [2], "test_scenarios"),
        ("test_scenarios", "0002", "test_scenarios"),
        ("train_scenarios", [], "train_scenarios"),
        ("train_scenarios", ["0002"], "overlap"),
        ("train_scenarios", ["0001", "0001"], "train_scenarios"),
        ("split_seed", "42", "split_seed"),
        ("env_seeds", [], "env_seeds"),
        ("env_seeds", 42, "env_seeds"),
        ("env_seeds", [0, "1"], "env_seeds"),
        ("env_seeds", [1.0], "env_seeds"),
        ("env_seeds", [True], "env_seeds"),
        ("env_seeds", [None], "env_seeds"),
        ("episode_steps", False, "episode_steps"),
        ("thermal_limit_scale", 0, "thermal_limit_scale"),
    ],
)
def test_invalid_config(tmp_path, key, value, error):
    path = tmp_path / "invalid.json"
    data = json.loads(CI_CONFIG.read_text())
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_config(path)
