#!/usr/bin/env bash
# Use the checksummed sources and verify the merge sequence at 0.8.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=${2:?output folder}
mkdir -p "$dir/cache" "$dir/trees"
python -m benchmarks.threshold_kabsch prepare "$1" "$1" "$dir/cache"
for id in 7PTK 7PTL 7PTQ 7PTS 7QDU; do
    cp "results/tree-controls/$id.npz" "$dir/trees"
    python -m benchmarks.timed_tree_cut "$dir/cache" "$dir/trees" "$id"
done
