#!/usr/bin/env bash
# Rebuild the cache of 30 predictions per target from the frozen selection.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=$(realpath -m "${2:?new output directory}")
mkdir -p "$dir"
python benchmarks/prepare_rna.py "$1" "$dir/cache" --test42 --manifest "$dir/manifest.csv"
cmp "$dir/manifest.csv" results/test42/manifest.csv
python -m benchmarks.prepare_exact "$dir/cache" "$1/RNA3D_decoys/level1/fasta" "$dir/data" --preserve-decimals
