from pathlib import Path

from .config import BenchmarkConfig, load_config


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
