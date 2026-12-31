#!/usr/bin/env bash
# Plot in an isolated copy because some original scripts also write CSVs.
set -euo pipefail
dest=$(realpath -m "${1:-figures}")
mkdir -p "$dest"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp -r benchmarks metrictm.py reports results "$work/"
cd "$work"
mkdir paper
export MPLBACKEND=Agg PYTHONPATH="$work"
python -m benchmarks.plot_full42
python -m benchmarks.plot_paper_long_pools
python -m benchmarks.plot_paper_groups
python reports/gap-trace/analyse.py
python reports/si-gains/plot.py
folder=reports/followup/md/R2454/full_graph
python -c 'from benchmarks.md_r2454_archive_figure import plot_saved, Path; import sys; plot_saved(Path(sys.argv[1]))' "$folder"
cp "$folder/maximum_groups.pdf" reports/gap-trace/gap.pdf paper/{screen42,long-pools,r2454-agreement,length-timing,query-hits,score-distributions,refinement}.pdf "$dest/"
