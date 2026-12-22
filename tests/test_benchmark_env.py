from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.env import apply_benchmark, make_env

grid2op = pytest.importorskip("grid2op")
lightsim = pytest.importorskip("lightsim2grid")
CI = load_config(DEFAULT_CONFIG.with_name("bus14-stressed-ci.json"))


def test_stressed_splits():
    with grid2op.make(CI.dataset, test=True, backend=lightsim.LightSimBackend()) as base:
        expected = base.get_thermal_limit() * CI.thermal_limit_scale
        full_steps = base.max_episode_duration()
        assert full_steps > CI.episode_steps

    for split, names in [("train", {"0000", "0001"}), ("test", {"0002"})]:
        with make_env(split, CI) as env:
            chronics = env.chronics_handler
            assert {Path(p).name for p in chronics.available_chronics()} == names
            assert chronics.get_name() in names
            assert env.parameters.MAX_SUB_CHANGED == env.parameters.MAX_LINE_STATUS_CHANGED == 1
            expected_steps = CI.episode_steps if split == "test" else full_steps
            assert env.max_episode_duration() == expected_steps
            for _ in range(3):
                env.reset()
                assert chronics.get_name() in names
                assert env.max_episode_duration() == expected_steps
                np.testing.assert_allclose(env.get_thermal_limit(), expected)

            other = "0002" if split == "train" else "0000"
            with pytest.raises(grid2op.Exceptions.ChronicsError):
                env.set_id(other)


def test_reject_invalid_split():
    with grid2op.make(CI.dataset, test=True, backend=lightsim.LightSimBackend()) as env:
        with pytest.raises(ValueError, match="split"):
            apply_benchmark(env, CI, "validation")
        with pytest.raises(ValueError, match="missing"):
            apply_benchmark(env, replace(CI, test_scenarios=("missing",)), "train")
        with pytest.raises(ValueError, match="missing"):
            apply_benchmark(env, replace(CI, train_scenarios=("missing",)), "test")


@pytest.mark.parametrize("split", ["train", "test"])
def test_unlisted_scenario_stays_out_of_both_splits(split):
    # Simulate 0001 being added to the dataset after this benchmark was frozen.
    config = replace(CI, train_scenarios=("0000",))
    with make_env(split, config) as env:
        assert len(env.chronics_handler.available_chronics()) == 1
        with pytest.raises(grid2op.Exceptions.ChronicsError):
            env.set_id("0001")
