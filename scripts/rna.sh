#!/usr/bin/env bash
# Run from the repository root in the synced environment.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(realpath -m "${2:?supply an output directory}")
mkdir -p "$work"
case "$1" in
prepare)
    python -m benchmarks.full42_certprep "${3:?prepared input folder}" "$work/cache" "$work/models.csv"
    cmp results/full42/models.csv "$work/models.csv"
    ;;
rk)
    python -m benchmarks.full42_bench_rk "$work/cache" "$work" 0 1
    python scripts/check_rk.py "$work"
    ;;
build)
    bash scripts/kernel.sh "$work"
    ;;
verify)
    n=$(python -m benchmarks.full42_cert "$work")
    for ((i=0;i<n;i++)); do python -m benchmarks.full42_cert "$work" "$i"; done
    bash "$0" merge "$work"
    ;;
merge)
    mkdir -p "$work/verified"
    cp results/full42/models.csv "$work/verified/"
    python -m benchmarks.full42_certcheck "$work" "$work/verified"
    python -m benchmarks.full42_bench_audit results/full42-bench/pairs.csv.gz "$work/verified/certified.csv.gz"
    ;;
us)
    src=${3:?US-align source tree}
    for mode in fixed motion; do
        defs=()
        if [[ $mode == motion ]]; then defs=(-DEXPORT_MOTION); fi
        g++ -std=c++17 -O3 -shared -fPIC -I"$src" "${defs[@]}" reports/kabsch-scaling/fixed.cpp -o "$work/$mode.so"
    done
    for i in {0..31}; do
        python -m benchmarks.full42_bench_us "$work/cache" "$work" "$i" 32
        python -m benchmarks.full42_bench_polish "$work/cache" "$work" "$i" 32
    done
    python -m benchmarks.full42_bench_collect "$work" "$work/out" 32
    python -c 'from benchmarks.full42_bench_polish import collect, Path, sys; p=Path(sys.argv[1]); collect(p,p/"out",32)' "$work"
    python -m benchmarks.full42_bench_audit "$work/out/pairs.csv.gz" results/full42/certified.csv.gz
    ;;
*) echo "Use prepare, rk, build, verify, merge or us" >&2; exit 2;;
esac
