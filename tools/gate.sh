#!/usr/bin/env bash
# Phase gate: differential tests against the C++ reference for both HighsInt
# widths, then the mutation check. Usage: tools/gate.sh [scale]
# (scale multiplies the case counts; the Phase 1 sign-off used 10)
set -euo pipefail
cd "$(dirname "$0")/.."
scale="${1:-1}"
for v in int32 int64; do
  [ -f "reference/build-$v/HConfig.h" ] || tools/build_reference.sh "$v" configure-only
done
HIGHS_ORACLE_SCALE="$scale" cargo test -p highs-oracle -- --test-threads="$(nproc)"
HIGHS_ORACLE_SCALE="$scale" cargo test -p highs-oracle --features highsint64 -- --test-threads="$(nproc)"
python3 -I tools/mutants.py
echo "gate passed (scale $scale)"
