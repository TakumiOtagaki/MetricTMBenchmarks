#!/usr/bin/env bash
# Replay source poses and recombine the stored search exclusions.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=${2:?new output folder}
mkdir -p "$dir"
ref=results/extended_study/protein_replication
python -m benchmarks.external_protein_prepare "$1" "$dir/cache" "$dir/roster.csv"
cmp "$dir/roster.csv" "$ref/roster.csv"
cp -R "$ref" "$dir/checks"
python -m benchmarks.protein_witness_replay "$dir/cache" "$dir/checks"
python -m benchmarks.protein_replication_summary graph "$dir/cache" "$dir/checks" --prediction-cliques
python scripts/protein_counts.py "$dir/checks"
