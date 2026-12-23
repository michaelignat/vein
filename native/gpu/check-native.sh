#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  echo "Compiling Metal 3 driver shim (vein_metal.m)..."
  clang -std=c23 -fobjc-arc -Wall -Wextra -Werror -c "$ROOT/vein_metal.m" -o "$OUT/vein_metal.o"
  echo "Metal 3 shim + C23 ABI static_asserts verified."
else
  echo "Compiling Vulkan 1.3 driver shim (vein_vulkan.c)..."
  clang -std=c23 -Wall -Wextra -Werror -c "$ROOT/vein_vulkan.c" -o "$OUT/vein_vulkan.o"
  echo "Vulkan 1.3 shim + C23 ABI static_asserts verified."
fi
