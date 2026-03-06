#!/usr/bin/env bash
set -euo pipefail

CLANG=/opt/homebrew/Cellar/llvm/22.1.0/bin/clang++
ENZYME_PLUGIN=/opt/homebrew/lib/ClangEnzyme-22.dylib
ENZYME_INCLUDE=/opt/homebrew/Cellar/enzyme/0.0.249_1/include
SOURCE=smoothing.cpp
OUTPUT=smoothing

echo "Compiling $SOURCE with Enzyme autodiff..."
"$CLANG" \
  -O1 \
  -std=c++17 \
  -fplugin="$ENZYME_PLUGIN" \
  -I"$ENZYME_INCLUDE" \
  "$SOURCE" -lm -o "$OUTPUT"

echo "Running $OUTPUT $*..."
./"$OUTPUT" "$@"
