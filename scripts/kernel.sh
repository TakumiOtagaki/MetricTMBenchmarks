#!/usr/bin/env bash
# Build the kernels required by the fixed-correspondence verifier.
set -euo pipefail
work=${1:?give a fresh output directory}
mkdir -p "$work/cert"
awk -F, 'BEGIN{print "sites,molecule"} NR>1{print $2",rna"}' results/review-1221/updates.csv > "$work/sites.csv"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_STATIONARY_ROTATION=1 benchmarks/rigid_search/relative.cpp -o "$work/stationary.so"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 benchmarks/rigid_search/certify.cpp -o "$work/rigid.so"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_MAX_SITES=192 benchmarks/weight_curvature_native.cpp -o "$work/curvature.so"
python3 -m benchmarks.rotation_pool "$work/sites.csv" "$work/kern"
