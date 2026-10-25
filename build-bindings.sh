#!/usr/bin/env bash
# Build the catapultpy Python bindings into the active Python environment.
#
# Activate the ZeroRAG environment first (e.g. `conda activate catazero`).
# Re-run after every change to Catapult's Rust code: the installed module is a
# compiled binary, so ZeroRAG keeps using the old one until it is rebuilt.
set -euo pipefail

cd "$(dirname "$0")/src/third_party/catapult/bindings"

python -m pip install --quiet "maturin>=1.8,<2.0"

# maturin refuses to run when both a venv and a conda env are active
if [[ -n "${VIRTUAL_ENV:-}" && -n "${CONDA_PREFIX:-}" ]]; then
    unset CONDA_PREFIX
fi

python -m maturin develop --release
python -c "import catapultpy; print('catapultpy built for', catapultpy.__file__)"
