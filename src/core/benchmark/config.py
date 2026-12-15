import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "benchmark" / "bus14-stressed.json"


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    dataset: str
    thermal_limit_scale: float
    split_seed: int
    train_scenarios: tuple[str, ...]
    test_scenarios: tuple[str, ...]
    env_seeds: tuple[int, ...]
    episode_steps: int
    # True loads Grid2Op's small bundled dataset for CI. The train/test split is chosen separately.
    test_data: bool = False
    # Resolved filename for evaluation metadata. Empty for manually constructed configs.
    source: str = ""

    def __post_init__(self):
        if type(self.episode_steps) is not int or self.episode_steps <= 0:
            raise ValueError("episode_steps must be a positive integer")
        scale = self.thermal_limit_scale
        if type(scale) not in (int, float) or not 0 < scale < float("inf"):
            raise ValueError("thermal_limit_scale must be a positive finite number")
        if type(self.split_seed) is not int:
            raise ValueError("split_seed must be an integer")
        if not self.env_seeds or any(type(seed) is not int for seed in self.env_seeds):
            raise ValueError("env_seeds must be a nonempty sequence of integers")
        for key in ("test_scenarios", "train_scenarios"):
            names = getattr(self, key)
            if not names or not all(isinstance(s, str) and s for s in names):
                raise ValueError(f"{key} must contain scenario names")
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate entries in {key}")
        if set(self.train_scenarios).intersection(self.test_scenarios):
            raise ValueError("Train and test scenarios overlap")


def load_config(path: str | Path | None = None) -> BenchmarkConfig:
    """Prefer an explicit path, then SMARTGRID_BENCHMARK, then the full bus14 benchmark."""
    if path is None:
        path = os.environ.get("SMARTGRID_BENCHMARK") or DEFAULT_CONFIG
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("test_scenarios", "train_scenarios"):
        if not isinstance(data.get(key), list) or not data[key]:
            raise ValueError(f"{path}: expected a nonempty {key} list. Run scripts/make_split.py.")
        data[key] = tuple(data[key])
    if "split_seed" not in data:
        raise ValueError(f"{path}: missing split_seed")
    if not isinstance(data.get("env_seeds"), list):
        raise ValueError("env_seeds must be a list of integers")

    data["source"] = str(path)
    data["env_seeds"] = tuple(data["env_seeds"])
    return BenchmarkConfig(**data)
