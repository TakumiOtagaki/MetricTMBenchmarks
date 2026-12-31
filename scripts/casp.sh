#!/usr/bin/env bash
# The four comparisons are selected examples, not a frequency sample.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
src=${1:?CASP16 root}
out=${2:?output directory}
mkdir -p "$out"
c++ -std=c++17 -O3 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_STATIONARY_ROTATION=1 benchmarks/rigid_search/relative.cpp -o "$out/stationary.so"
python -m benchmarks.casp16_inversions "$src" results/extended_study/casp16_pose.csv results/extended_study/casp16_order.csv "$out/stationary.so" "$out/inversions.csv" --nodes 100000 --depth 19 --bracket --also-control
