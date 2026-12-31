#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -shared -fPIC benchmarks/ordered_pairs.cpp -o "$TMPDIR/order.so"
python3 -m benchmarks.align_three .full42-run/cache .full42-run/three "$TMPDIR/order.so"
