# Smart Grid RL Agent

This project builds a reinforcement learning (RL) agent to manage electric power grid operations in a simulated environment using Grid2Op. The agent's goals are to optimize power flows, minimize overload and contingency risks, and increase grid resilience through autonomous decision-making. The development environment and experiments are fully containerized with Docker to ensure reproducibility across contributors.

## **Key goals:**

- **Optimize:** reduce losses and improve operational metrics.
- **Safeguard:** avoid line overloads and prevent cascading failures.
- **Automate:** evaluate RL approaches for real-time or near-real-time control.

**Disclaimer:** This repository is for research and simulation only. Do not use the code for live production systems without extensive validation and domain expert review.

## **Table of Contents**

- **Overview**
- **Quickstart (Docker)**
- **Project Structure**
- **Contributing Guidelines**
- **Experimental/Test Work**
- **References**

## **Overview**

The environment is provided by [Grid2Op](https://github.com/Grid2op/grid2op), which simulates power grid physics and operational constraints. Agents interact with the environment via actions (topology changes, redispatch, curtailment, etc.) and receive observations and rewards. This repo contains baseline RL agents, environment wrappers, utilities for reward shaping, training and evaluation scripts, and notebooks for analysis.

## **Quickstart (for development)**

**prerequisites:** Docker running (Docker Engine on Linux, Docker Desktop on macOS/Windows), VS Code with the Dev Containers extension (ms-vscode-remote.remote-containers), the repo cloned locally.

### Git hooks

Run once per clone **on the host** (requires [uv](https://docs.astral.sh/uv/)), before opening the dev container:

```bash
uv sync
bash scripts/setup-git-hooks.sh
```

This installs pre-commit hooks and configures notebook output filtering.

Installing hooks on the host allows commits from both local Git clients and the dev container.

- Ruff linting and formatting (excluding `third_party/` and `sandboxes/`).
- File size limit (5000 KB), private key and merge conflict detection.
- YAML validation and whitespace cleanup.
- Notebook outputs in `sandboxes/` are stripped when staging, while local outputs are preserved.

If hooks modify files, review and stage the changes before committing again.
To run checks manually, use `uv run pre-commit run`.

### Dev container

how to develop using devcontainers (in vscode):

- at proj root: ctrl+shift+P : “Dev Containers: Rebuild and Reopen in Container”
- ctrl+shift+P: Create New Terminal (With Profile): bash

known issues:

best practices/gotchas:

- closing the remote connection doesn’t prune the container, only stops it. “Dev Containers: reopen in container” only runs the post-creation part of the setup tooling (building, values from `.env`, `updateContentCommand`, dotfiles). “Dev Containers: rebuild and reopen in container” guarantees predictability
- “Dev Containers: Reopen Folder Locally/Reopen Folder in WSL” to go back
- ctrl+, : Dev Containers: Default Extensions : here put your preferential extension which require being installed in the container to work such as linters or Claude Code for VSCode (in the ID form, like yzhang.markdown-all-in-one)
- Dev Containers can’t use an untitled workspace (from “Add Folder to Workspace”) and advises saving the workspace in a file. You can make a smart-grid.code-workspace file at proj root.

    ```json
    {
     "folders": [
      {
       "path": "."
      }
     ]
    }
    ```

- inspection/deletion: `docker`:
  - `container prune` → remove all stopped containers
  - `image prune -a` → remove all images without at least one container associated to them
  - `system prune -a --volumes` → remove:
    - all stopped containers
    - all networks not used by at least one container
    - all anonymous volumes not used by at least one container
    - all images without at least one container associated to them
    - all build cache
  - `system df -v`→ all info
- (for advanced environment personalisation, such as requiring installing binaries)
**dotfiles** (personal shell setup, e.g. oh-my-posh): keep a public git repo with an executable `install.sh`, then in VS Code user settings set:

    ```json
      "dotfiles.repository": "https://github.com/<you>/dotfiles",  
      "dotfiles.targetPath": "~/dotfiles",  
      "dotfiles.installCommand": "install.sh"
    ```

    It’s cloned and run once per container creation, as `nonroot`, with no sudo and no prompts, so install user-level things only (`~/.local/bin`, `~/.bashrc`).

### Optional NVIDIA GPU support

On a host with GPU access enabled in Docker, select **Smart Grid (CUDA GPU)** in
VS Code Dev Containers. The GPU configuration defaults to `--extra cuda-rl`.
If you set `SYNC_EXTRAS` in `.env`, that value takes precedence.

To use the same setup from a terminal, run the following from the repository root.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d dev
docker compose exec dev bash -c 'uv sync --locked $SYNC_EXTRAS && python scripts/setup_action_spaces.py'
docker compose exec dev python -c "import torch; print(torch.cuda.get_device_name())"
```

### Apple Silicon GPU (experimental)

Run these commands in a native macOS terminal. The Linux devcontainer cannot use Metal.
On macOS, the `cpu` extra installs the standard PyPI build of PyTorch with MPS support.

```bash
uv sync --locked --extra cpu
uv run --no-sync python -c "from core.device import resolve_device; print(resolve_device())"
```

Expect `mps` on a supported Mac. Use `resolve_device("cpu")` if a model needs operations
unavailable on MPS.

### Running a PyTorch model on CPU, CUDA or MPS

With a Torch extra installed, `core.device` selects CUDA first, then Apple MPS, then CPU.
This example assumes you have created a matching `model` and an `inputs` tensor.

```python
import torch

from core.device import load_checkpoint, resolve_device

device = resolve_device()  # Use resolve_device("cpu") to force CPU.
model = load_checkpoint(model, "weights.pt", device=device).eval()
with torch.inference_mode():
    predictions = model(inputs.to(device))
```

For an in-memory model, use `model.to(device)` directly. For a checkpoint containing
several entries, pass the weights key, e.g. `state_key="model_state_dict"`. Loading
restores the model weights only. Keep `allow_pickle=False` unless a trusted legacy
checkpoint requires it.

## Project Structure

- **`core/`** – main Python package with the project’s implementation  
  - **`core/envs/`** – environment wrappers around Grid2Op, configuration and registration of environments  
  - **`core/agents/`** – agent interfaces and implementations (baseline agents, RL agents, heuristics)  
  - **`core/training/`** – training loops, callbacks (logging, checkpointing), and integration with configs  
  - **`core/evaluation/`** – evaluation pipelines, metrics, and reporting utilities  
  - **`core/utils/`** – shared helpers (logging, seeding, config loading, path utilities, etc.)  
  - **`core/scripts/`** – Python entrypoints for running training/evaluation (e.g. `train_agent.py`, `evaluate_agent.py`)  
  - **`core/tests/`** – tests for the modules inside `core/` (unit and integration tests)

- **`sandboxes/`** – transient notebooks, prototyping scripts, and exploratory analysis.  
  Use this for experiments that are **not** yet production-ready; once stabilized, code should be promoted into `core/`.

- **Root files**  
  - **`README.md`** – main documentation and quickstart  
  - **`pyproject.toml`** – Python dependencies and project metadata (managed via `uv`)  
  - **`Dockerfile` / `docker-compose.yml`** (planned) – containerized development and execution environment

## **Contributing Guidelines**

- **Commits:** Please follow the Conventional Commits specification for all commit messages.

 Example: `feat(agent): add PPO baseline for top-5 grid`

 Quick cheatsheet:

- `feat(...)`: a new feature
- `fix(...)`: a bug fix
- `docs(...)`: documentation only changes
- `chore(...)`: build or tooling changes

- **Branches:**
  - `main`: stable code only.
  - Feature branches: `feature/<short-descriptor>` (e.g., `feature/rl-agent-baseline`).
  - Fix branches: `fix/<short-descriptor>`.

- **Pull Requests:** Open a PR from your feature branch into `main`. Include a clear description and motivation.

## **Experimental/Test Work**

    Place transient or prototype code in `sandboxes/` (use descriptive subfolders, e.g., `sandboxes/grid_creation`, `sandboxes/public_grid2op_caseA`). Ensure each sandbox contains a short `README.md` describing purpose, entrypoint scripts, config file names, and any external references. Promote any stable or shared utilities back to `experiments/` or `agent/` once they are no longer experimental.

## **References**

- Grid2Op project: <https://github.com/Grid2op/grid2op>
- Grid2Op documentation: <https://grid2op.readthedocs.io/en/latest/>
