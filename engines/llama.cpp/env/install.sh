#!/usr/bin/env bash
# Build the llama.cpp environment in engines/llama.cpp/env/.
#
# The builds follow engines/llama.cpp/llama.cpp/docs/build.md (the CPU build and the CUDA section):
#   build/cuda  the CPU and the CUDA backend, for the RTX 4090 (compute capability 8.9)
#   build/cpu   the CPU backend only, with the native instructions of this CPU (GGML_NATIVE, on by default)
# Both are Release builds, the build type of the documentation. They are the builds that we measure.
#
# .venv holds two things:
#   - the CUDA toolkit from the NVIDIA pip packages. The system toolkits (12.4, 12.6) and CUDA 13.0 do not
#     compile against glibc 2.43 of this Ubuntu (math_functions.h declares rsqrtf without noexcept).
#     CUDA 13.5 compiles. A 13.5 program runs on the 13.0 driver (580) because the build holds SASS for
#     compute capability 8.9 (89-real), so the driver never compiles PTX of the newer toolkit.
#   - the Python of the conversion scripts: requirements-convert_hf_to_gguf.txt and gguf-py, editable from
#     the submodule.
set -euo pipefail

# Work from the directory of this script, so that every path below is relative to it.
cd "$(dirname "${BASH_SOURCE[0]}")"
SRC=../llama.cpp

# A uv-managed interpreter keeps the environment independent of the system and conda Pythons.
# --seed installs pip: without it, `pip` after `activate` is the first pip on PATH, outside this environment.
# --prompt names the environment of this engine in the shell prompt, (env) otherwise.
uv venv --python 3.12 --managed-python --allow-existing --seed --prompt env_llama.cpp
uv pip install --python .venv/bin/python \
    "nvidia-cuda-nvcc==13.5.*" "nvidia-cuda-runtime==13.5.*" "nvidia-cuda-cccl" "nvidia-cublas"
uv pip install --python .venv/bin/python \
    -r "$SRC/requirements/requirements-convert_hf_to_gguf.txt" --editable "$SRC/gguf-py"

# The CUDA 13 packages put the toolkit in nvidia/cu13 (bin/nvcc, include/, lib/).
CUDA_ROOT="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13"
# The packages hold only the versioned libraries (libcudart.so.13). The linker needs the names without a version.
for lib in cudart cublas cublasLt; do
    ln -sf "lib$lib.so.13" "$CUDA_ROOT/lib/lib$lib.so"
done

# nvcc puts CUDA_ROOT/lib on its link line (nvcc.profile), so CMake takes it for a directory of the system and
# writes no RPATH for it. CMAKE_BUILD_RPATH adds it, so that the linker and the loader find libcudart.so.13.

cmake -S "$SRC" -B build/cuda -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_BUILD_RPATH="$CUDA_ROOT/lib"
cmake --build build/cuda

cmake -S "$SRC" -B build/cpu -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/cpu

# The record of what the resolver installed. The submodule commit is the record of the engine itself.
uv pip freeze --python .venv/bin/python --exclude-editable > requirements.frozen.txt
