#!/usr/bin/env bash
# Build the vLLM environment in engines/vllm/env/.venv.
#
# This is the Python-only build that vLLM documents in
# engines/vllm/vllm/docs/getting_started/installation/gpu.cuda.inc.md. vLLM has two halves:
#   - The Python code (vllm/**/*.py). It runs from the pinned submodule (editable install), so the code
#     that runs is the code that the notes cite. A change in the submodule takes effect at the next run.
#   - The compiled CUDA and C++ extensions (csrc/ -> vllm/*.so). Git has only their source. With
#     VLLM_USE_PRECOMPILED=1, setup.py downloads the wheel that vLLM built from the pinned commit, copies
#     only its .so files into the submodule (gitignored), and discards the rest of the wheel. This replaces
#     a CUDA build of csrc/ that takes an hour or more.
# The dependencies (torch, flashinfer, ...) come from PyPI and the PyTorch index, as in any install.
set -euo pipefail

# Work from the directory of this script, so that every path below is relative to it.
cd "$(dirname "${BASH_SOURCE[0]}")"

# A uv-managed interpreter keeps the environment independent of the system and conda Pythons.
# --seed installs pip: without it, `pip` after `activate` is the first pip on PATH, outside this environment.
# --prompt names the environment of this engine in the shell prompt, (env) otherwise.
uv venv --python 3.12 --managed-python --allow-existing --seed --prompt env_vllm
# VLLM_PRECOMPILED_WHEEL_COMMIT selects the wheel of the pinned commit on https://wheels.vllm.ai/<commit>/.
# vLLM publishes a wheel there for each commit of main and each release tag. Without the variable,
# setup.py takes the wheel of the last commit that the checkout shares with main (vllm/setup.py:1213).
# The pin is a release tag on a release branch, so that commit is where the branch left main, and its
# .so files do not have the fixes of the release.
VLLM_PRECOMPILED_WHEEL_COMMIT="$(git -C ../vllm rev-parse HEAD)" VLLM_USE_PRECOMPILED=1 uv pip install --python .venv/bin/python \
    --editable ../vllm --torch-backend=auto
.venv/bin/vllm download-kernels
# The record of what the resolver installed. The submodule commit is the record of the engine itself.
uv pip freeze --python .venv/bin/python --exclude-editable > requirements.frozen.txt
