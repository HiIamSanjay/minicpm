#!/usr/bin/env bash
# Rebuilds the engine. Needed only after moving this folder or changing the engine source.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/engine"; unset PYTHONPATH LD_LIBRARY_PATH
C="${CUDA_DIR:-/usr/local/cuda-12.8}"
rm -rf build  # build files hold absolute paths, so always start clean
ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$C/bin/nvcc" -DCUDAToolkit_ROOT="$C" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DLLAMA_CURL=OFF
nice cmake --build build --target llama-server -j "$(( $(nproc) > 6 ? $(nproc) - 6 : 1 ))"
