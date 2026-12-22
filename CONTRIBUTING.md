# Contributing to Smart Grid RL Agent

Welcome! This guide summarizes how we organize code, use Git, and review pull requests in this repository. For full environment onboarding, study guides, and research notes, see the [Project Wiki](https://github.com/Industrial-Data-Science-AGH/smart-grid/wiki) (especially [Getting Started](https://github.com/Industrial-Data-Science-AGH/smart-grid/wiki/getting-started)).

---

## 1. Repository Layout & Two-Tier Quality Model

We separate shared, production-quality code from personal experiments:

| Area | Purpose | Quality Rules |
| --- | --- | --- |
| `src/core/`, `scripts/`, `tests/` | Shared, reusable library code, CLIs, and unit tests | **Strict:** must pass `ruff check`, `ruff format --check`, and `pytest`; small focused PRs (~200–300 LOC); peer review required. |
| `sandboxes/<name>/` | Personal prototyping, notebooks, and exploratory scripts | **Lightweight:** excluded from `ruff` linting so you can iterate fast, but **no large binaries/checkpoints** (>5 MB). Outputs of `.ipynb` files are stripped on stage via `nbstripout`. Use `sandboxes/<name>/local/` for git-ignored scratch files. |
| `third_party/RL2Grid/` | Vendored upstream RL2Grid (`git subtree`) | **Read-only for features:** do not reformat or add project features here (see below). |

### Import & Naming Rules
- **One-way imports:** `sandboxes/` may import from `core`, never the reverse, and never from another person's sandbox. Once something in a sandbox is reusable, promote it into `src/core/` via a PR.
- **Avoid shadowing packages:** never name files `core.py`, `env.py`, `alg.py`, `common.py`, or `grid2op.py` inside `sandboxes/`.

---

## 2. Working with `third_party/RL2Grid`

Follow [third_party/README.rl2grid.md](third_party/README.rl2grid.md):
- **Do not reformat** files inside `third_party/RL2Grid/` — it causes conflicts on every upstream update.
- **New features go in `src/core/`**, not in `third_party/RL2Grid/`. Only targeted bug fixes (`rl2grid: ...`) belong in `third_party/RL2Grid/`.
- **Import boundary (`[tool.pyright]` in `pyproject.toml`):** any module that directly imports RL2Grid's top-level packages (`alg`, `common`, `env`) **must live under `src/core/rl2grid_dep/`** and call `importer.ensure_on_path()` first.

---

## 3. Local Setup & Checks Before Opening a PR

1. **Install Git hooks once per clone on your host** (requires [`uv`](https://docs.astral.sh/uv/); works on Linux/WSL and Apple Silicon macOS for dev tooling):
   ```bash
   uv sync
   bash scripts/setup-git-hooks.sh
   ```
   Running hooks setup on the host ensures commits work both from host Git/IDE clients and inside the dev container.
   > **Note for macOS (`darwin/arm64`):** only plain `uv sync` (dev tooling) is officially supported on the host; run training and full RL code inside the Linux dev container (`README.md`).
2. **Run local checks** (inside the dev container for full `cpu-rl` tests, or host for linting):
   ```bash
   uv run ruff check src scripts tests
   uv run ruff format --check src scripts tests
   uv run pytest
   ```
3. **Lockfile hygiene:** whenever you change dependencies in `pyproject.toml`, run `uv lock` and commit `pyproject.toml` and `uv.lock` together.

---

## 4. Git, Branches & Pull Requests

### Branches & Commits
- Always start from an up-to-date `main` (`git switch main && git pull --ff-only`).
- Name branches after the feature/fix, not people (except personal learning branches):
  - `feat/<short-name>` or `feature/<short-name>`
  - `fix/<short-name>`
  - `docs/<short-name>`
  - `chore/<short-name>`
- Follow **Conventional Commits**: `feat(scope): ...`, `fix(scope): ...`, `docs: ...`, `chore: ...`, `test(scope): ...`.
- On shared branches, bring in updates from `main` with `git merge origin/main` (avoid force-pushing or rebasing shared history).

### Pull Requests & Merge Rules
- **1 PR = 1 focused issue** (~200–300 LOC where practical). Link the issue with `Closes #<number>` so the project board (**Smart Grid Agent Planner**) updates automatically.
- **Required before merge:**
  - At least **1 team approval** and all review threads resolved.
  - Both CI checks green: **`Lint, Format & Test`** (`ci.yml`) and **`ci ok`** (`devcontainer.yml`).
- **Squash and merge is the default:** every regular PR lands on `main` as a single clean commit and its head branch is **deleted automatically**.
  - **Never reuse a squashed branch** for follow-up work — always create a fresh branch from `main`.
  - **Exception:** upstream `git subtree` updates to `third_party/RL2Grid` use a regular merge commit (admin bypass) so subtree metadata is preserved.

---

## 5. AI-Assisted Development

Using AI coding assistants is encouraged for prototyping, debugging, and boilerplate. However, because this is a research repository:
- **You own every line in your PR** and must be able to explain and defend it during review and Demo Day.
- Split large AI-assisted explorations into small, tested PRs rather than opening multi-thousand-line diffs.

