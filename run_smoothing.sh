#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLANG=/usr/lib/llvm18/bin/clang++
ENZYME_PLUGIN="$SCRIPT_DIR/ClangEnzyme-18.so"
export LD_LIBRARY_PATH="$SCRIPT_DIR:${LD_LIBRARY_PATH:-}"
SOURCE=smoothing.cpp
OUTPUT=smoothing

echo "Compiling $SOURCE with Enzyme autodiff..."
"$CLANG" \
  -O1 \
  -std=c++17 \
  -fplugin="$ENZYME_PLUGIN" \
  "$SOURCE" -lm -o "$OUTPUT"

echo "Running $OUTPUT $*..."
./"$OUTPUT" "$@"
