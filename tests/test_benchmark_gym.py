import pickle

import pytest

from core.benchmark.config import DEFAULT_CONFIG, load_config
from core.benchmark.env import make_gym_env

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
