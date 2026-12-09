#!/usr/bin/env bash
# Configure and build the pinned C++ HiGHS reference (the oracle the port is compared against).
# Usage: tools/build_reference.sh [int32|int64] [configure-only]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
variant="${1:-int32}"
src="$here/upstream/HiGHS"
bld="$here/reference/build-$variant"
inst="$here/reference/install-$variant"
int64=OFF; case "$variant" in int64*) int64=ON;; esac
# Variants ending in -zlib are built with ZLIB=ON (compressed input, Phase 4).
zlib=OFF; case "$variant" in *-zlib) zlib=ON;; esac
mkdir -p "$here/reference"
# The oracle and the port compare the version banner including ten hash digits.
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.abbrev GIT_CONFIG_VALUE_0=10 \
  cmake -S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release -DHIGHSINT64=$int64 \
  -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DZLIB=$zlib -DCMAKE_INSTALL_PREFIX="$inst" \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > "$here/reference/configure-$variant.log" 2>&1
if [ "${2:-}" = configure-only ]; then exit 0; fi
cmake --build "$bld" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}" > "$here/reference/build-$variant.log" 2>&1
cmake --install "$bld" > "$here/reference/install-$variant.log" 2>&1
echo "reference $variant built: $inst"
