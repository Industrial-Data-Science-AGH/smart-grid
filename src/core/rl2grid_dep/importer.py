"""The one place that knows where the vendored RL2Grid lives.

RL2Grid is not an installed package: it sits in third_party/RL2Grid and imports
itself through generic top-level names (alg, common, env). Anything that needs
it calls ensure_on_path() first, from any working directory:

    from core.rl2grid_dep import importer
    importer.ensure_on_path()
    from env.utils import auxiliary_make_env   # example; RL2Grid's own module

"""

import sys
from pathlib import Path

TOP_LEVEL = ("alg", "common", "env")  # RL2Grid's packages, as it imports them


def path() -> Path:
    """Absolute path of the RL2Grid folder; fails clearly if it isn't there."""
    root = Path(__file__).resolve().parents[3] / "third_party" / "RL2Grid"
    if not (root / "main.py").is_file():
        raise FileNotFoundError(
            f"RL2Grid not found at {root}. core must be installed in editable mode "
        )
    return root


def ensure_on_path() -> Path:
    """Put RL2Grid first on sys.path, once, and refuse to run on a name clash."""
    root = path()
    for name in TOP_LEVEL:
        module = sys.modules.get(name)
        origin = getattr(module, "__file__", None) or ""
        if module is not None and not origin.startswith(str(root)):
            raise ImportError(
                f"a module named {name!r} is already imported from {origin or module!r}; "
                f"it would shadow RL2Grid's {name!r}. Rename your file (e.g. no env.py in sandboxes)."
            )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def main_py() -> Path:
    """RL2Grid's entry point, for scripts that run it with runpy."""
    return path() / "main.py"
