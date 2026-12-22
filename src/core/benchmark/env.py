from pathlib import Path
from zipfile import ZipFile

import numpy as np

from core.rl2grid_dep import importer

from .config import BenchmarkConfig, load_config

# Match RL2Grid's bus14 topology baseline (185 values) so agents see the same inputs.
# These cover supply, demand, line loading, connectivity, overload duration and cooldowns.
# Later, test whether p_or (flow direction), q_or (reactive power) or hour_of_day
# (daily demand patterns) improves survival on validation scenarios.
DEFAULT_OBS_ATTRS = (
    "gen_p",
    "gen_theta",
    "load_p",
    "load_theta",
    "rho",
    "time_before_cooldown_line",
    "topo_vect",
    "line_status",
    "timestep_overflow",
    "time_before_cooldown_sub",
)


def apply_benchmark(env, config: BenchmarkConfig, split: str) -> None:
    """Configure a fresh Grid2Op environment once, then reset onto the selected split."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")

    chronics = env.chronics_handler.real_data
    available = {Path(p).name for p in chronics.available_chronics()}
    train, test = set(config.train_scenarios), set(config.test_scenarios)
    if missing := (train | test) - available:
        raise ValueError(f"Missing benchmark scenarios: {sorted(missing)}")

    selected = test if split == "test" else train
    chronics.set_filter(lambda path: Path(path).name in selected)
    chronics.reset()

    params = env.parameters
    params.MAX_SUB_CHANGED = 1
    params.MAX_LINE_STATUS_CHANGED = 1
    env.change_parameters(params)
    env.set_thermal_limit(env.get_thermal_limit() * config.thermal_limit_scale)
    # Training can use the entire scenario. Only evaluation has a fixed step budget.
    if split == "test":
        env.set_max_iter(config.episode_steps)
    env.set_id(0)
    env.reset()


def make_env(split: str, config: BenchmarkConfig | None = None):
    """Build a stressed LightSim environment. The caller owns the returned environment."""
    import grid2op
    from lightsim2grid import LightSimBackend

    config = config or load_config()
    env = grid2op.make(config.dataset, test=config.test_data, backend=LightSimBackend())
    try:
        apply_benchmark(env, config, split)
    except Exception:
        env.close()
        raise
    return env


def load_bus14_actions(n_actions: int = 50) -> np.ndarray:
    """Return action vectors in the same index order for training and evaluation."""
    with (
        ZipFile(importer.path() / "env/action_spaces.zip") as archive,
        archive.open("action_spaces/bus14_action_space.npy") as file,
    ):
        actions = np.load(file)
    if not 1 <= n_actions <= len(actions):
        raise ValueError(f"n_actions must be between 1 and {len(actions)}")

    # The first 50 actions match RL2Grid difficulty 0 and keep exploration manageable.
    # They include one no-op, 45 busbar changes and 4 line switches. A later experiment
    # could compare survival with all 209 actions at the same training budget.
    return actions[:n_actions]


def make_gym_env(
    split: str,
    n_actions: int = 50,
    obs_attrs=DEFAULT_OBS_ATTRS,
    config: BenchmarkConfig | None = None,
):
    """Expose the bus14 topology actions and flat observations to Gymnasium agents."""
    import gymnasium as gym
    from grid2op.gym_compat import BoxGymObsSpace, DiscreteActSpace, GymEnv

    config = config or load_config()
    if config.dataset != "l2rpn_case14_sandbox":
        raise ValueError("The bus14 actions require l2rpn_case14_sandbox")
    actions = load_bus14_actions(n_actions)

    with make_env(split, config) as env:
        obs = BoxGymObsSpace(env.observation_space, attr_to_keep=obs_attrs)
        act = DiscreteActSpace(env.action_space, action_list=actions)
        inner = GymEnv(env, shuffle_chronics=split == "train")

    # GymEnv owns a copy. Keep its converters internal so SB3 saves only plain spaces.
    inner.init_env.set_id(0)
    inner.observation_space = obs
    inner.action_space = act
    wrapped = gym.Wrapper(inner)
    wrapped.observation_space = gym.spaces.Box(obs.low, obs.high, dtype=obs.dtype)
    wrapped.action_space = gym.spaces.Discrete(act.n)
    return wrapped
