#!/usr/bin/env bash
set -euo pipefail

# --- Toolchain paths ---
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLANG=/usr/lib/llvm18/bin/clang++
ENZYME_PLUGIN="$SCRIPT_DIR/ClangEnzyme-18.so"

# CUDA toolkit from conda base
CUDA_HOME=/usr/local/cuda
CUDA_INCLUDE=$CUDA_HOME/include
CUDA_LIB=$CUDA_HOME/lib64

# Ensure linker can find LLVM lib (naming mismatch) and CUDA runtime
export LD_LIBRARY_PATH="$SCRIPT_DIR:$CUDA_LIB:${LD_LIBRARY_PATH:-}"

# GPU architecture (sm_61 = Pascal, e.g. GTX 1070/1080)
GPU_ARCH=sm_89

SOURCE=smoothing.cu
OUTPUT=smoothing_cuda

echo "Compiling $SOURCE with Enzyme + CUDA (arch=$GPU_ARCH)..."
"$CLANG" \
  -std=c++17 \
  -O2 \
  -fplugin="$ENZYME_PLUGIN" \
  --cuda-gpu-arch="$GPU_ARCH" \
  -I"$CUDA_INCLUDE" \
  -L"$CUDA_LIB" \
  -lcudart \
  "$SOURCE" -lm -o "$OUTPUT"

echo "Running ./$OUTPUT $*..."
./"$OUTPUT" "$@"
