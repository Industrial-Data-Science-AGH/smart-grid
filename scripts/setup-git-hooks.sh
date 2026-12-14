#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

# Verify that the required tools and configuration are available
uv run --no-sync nbstripout --version
uv run --no-sync pre-commit validate-config

# Install pre-commit hooks
uv run --no-sync pre-commit install

# Configure the notebook output filter
git config --local filter.nbstripout.clean 'uv run --no-sync nbstripout'
git config --local filter.nbstripout.smudge cat
git config --local filter.nbstripout.required true

echo "Pre-commit hooks and notebook filter configured successfully."
