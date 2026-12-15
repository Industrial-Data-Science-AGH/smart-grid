import pickle
from dataclasses import replace

import numpy as np
import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.env import load_bus14_actions, make_gym_env

gym = pytest.importorskip("gymnasium")
pytest.importorskip("grid2op")
pytest.importorskip("lightsim2grid")
CI = load_config(DEFAULT_CONFIG.with_name("bus14-stressed-ci.json"))


def test_gym_spaces_and_step():
    with make_gym_env("train", config=CI) as env:
        box, discrete = pickle.loads(pickle.dumps((env.observation_space, env.action_space)))
        assert type(box) is gym.spaces.Box
        assert type(discrete) is gym.spaces.Discrete
        assert discrete.n == 50
        actions = load_bus14_actions()
        for i in range(discrete.n):
            np.testing.assert_equal(env.unwrapped.action_space.from_gym(i).to_vect(), actions[i])
        obs, _ = env.reset(seed=0)
        assert box.contains(obs)
        obs, reward, terminated, truncated, _ = env.step(0)
        assert box.contains(obs)
        assert isinstance(reward, float)
        assert not terminated and not truncated


def test_custom_spaces_and_test_split():
    with make_gym_env("test", n_actions=2, obs_attrs=("rho",), config=CI) as env:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (20,)
        assert env.action_space.n == 2
        assert env.unwrapped.init_env.chronics_handler.get_name() == "0002"


def test_only_training_samples_scenarios():
    # Use the same two scenarios for each check. Reusing the seed repeats a random draw,
    # while evaluation advances to the next scenario regardless of the seed.
    swapped = replace(CI, train_scenarios=CI.test_scenarios, test_scenarios=CI.train_scenarios)
    for split, config in (("train", CI), ("test", swapped)):
        with make_gym_env(split, config=config) as env:
            chronics = env.unwrapped.init_env.chronics_handler
            env.reset(seed=42)
            first = chronics.get_name()
            env.reset(seed=42)
            second = chronics.get_name()
            if split == "train":
                assert first == second and first in CI.train_scenarios
            else:
                assert (first, second) == swapped.test_scenarios


@pytest.mark.parametrize("count", [0, 210])
def test_invalid_action_count(count):
    with pytest.raises(ValueError, match="n_actions"):
        load_bus14_actions(count)
