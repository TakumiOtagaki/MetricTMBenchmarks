#!/usr/bin/env bash
# Reconstruct the published R2454 graph in a fresh scratch directory.
set -euo pipefail
if [[ $# != 3 || ( $1 != quick && $1 != audit ) ]]; then
  echo "Usage: bash benchmarks/md_r2454_replay.sh quick|audit ARCHIVE.tar.gz|SOURCE_GRID.npz OUTPUT_PARENT" >&2
  exit 2
fi
mode=$1
source_input=$(realpath "$2")
mkdir -p "$3"
work=$(mktemp -d "$(realpath "$3")/R2454-replay.XXXXXXXX")
echo "Replay files: $work"
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
py=${METRICTM_PYTHON:-python3}
cif_py=${METRICTM_CIF_PYTHON:-$py}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
evidence=reports/followup/md/R2454
cp -R "$evidence/full_graph" "$work/graph"
cp "$evidence/certified_labels.npz" "$work/"
out=$work/graph
if [[ $source_input == *.npz ]]; then
  grid=$source_input
else
  "$cif_py" benchmarks/casp17_r2454.py "$source_input" "$work/R2454.npz"
  grid=$work/source.npz
  "$cif_py" -m benchmarks.md_r2454_full_graph prepare "$work/R2454.npz" "$source_input" "$grid"
fi
g++ -std=c++17 -O3 -fPIC -shared -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_TRANSLATION_DEPTH=36 benchmarks/rigid_search/certify.cpp -o "$work/rigid.so"
g++ -std=c++17 -O3 -fPIC -shared benchmarks/weight_curvature_native.cpp -o "$work/weights.so"
g++ -std=c++17 -O3 -fPIC -shared -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_STATIONARY_ROTATION=1 benchmarks/md_exact_stationary.cpp -o "$work/exact.so"
if [[ $mode == audit ]]; then
  g++ -std=c++17 -O3 -fPIC -shared benchmarks/md_fractional_verify.cpp -o "$work/fractional.so"
  g++ -std=c++17 -O3 -fPIC -shared -DMT_ROT_INTEGER_REPLAY benchmarks/md_rotation_edges.cpp -o "$work/rotation.so"
  "$py" -m benchmarks.md_r2454_fractional_replay "$grid" "$out/full_labels.npz" "$work/fractional.so" "$out"
  for stage in fast deep; do
    "$py" -m benchmarks.md_rotation_replay "$grid" "$out/full_labels.npz" "$out/rotation_$stage.npz" "$work/rotation.so" "$out/rotation_${stage}_replay.json"
  done
  "$py" -m benchmarks.md_r2454_score_replay "$grid" "$work/weights.so" "$out" results/extended_study/weight_curvature_R2454_{deep_all,deep4096,last11}.csv
  "$py" -m benchmarks.md_r2454_rigid_replay "$grid" "$work/rigid.so" "$out/required_rigid_replay.json" "$out/required_rigid.csv"
fi
"$py" -m benchmarks.md_r2454_exact_cell "$grid" "$work/exact.so" "$out/last_source_swapped.csv" --pairs 4211 1398 --pairs 1054 987 --depth 24 --swap-axes --cutoff .8
"$py" -m benchmarks.md_r2454_verified_graph "$grid" "$out"
"$py" -m benchmarks.md_r2454_persistence_verify "$grid" "$out/archive_complete.npz" "$out" "$work/weights.so" "$work/rigid.so"
"$py" -m benchmarks.md_r2454_exact_cell "$grid" "$work/exact.so" "$out/pair_winner_upper.csv" --pairs 4303 4694 --depth 28 --swap-axes --cutoff .911315
"$py" -m benchmarks.md_r2454_pair_persistence "$grid" "$out/archive_complete.npz" results/extended_study/r2454_high91/intervals.csv "$out" "$work/weights.so" "$work/rigid.so"
if [[ -n ${METRICTM_USALIGN:-} ]]; then
  "$py" -m benchmarks.md_r2454_usalign_recall "$grid" "$out/archive_complete.npz" "$METRICTM_USALIGN" "$out"
  "$py" -m benchmarks.md_r2454_usalign_tie "$grid" "$METRICTM_USALIGN" "$out"
fi
