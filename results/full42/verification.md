# Independent verification at 0.8

Inputs are the 42 Level 1 test targets from RNA3D-Decoy 1.0. We read the complete C3′ traces in sequence order. Within each target, we visit the 153 prediction paths in lexicographic order and retain the first occurrence of each coordinate array. This leaves 152 distinct traces. The rows in models.csv specify the zero-based indices, source paths and SHA-256 digests of the retained files. For target t, cache/t.npy contains the floating point traces and cache/t.npz preserves the original coordinate strings.

The final ledger has 27,052 acceptances and 454,940 rejections, with no unresolved pair. The first pass took 5,651.36 CPU seconds. The last four checks took another 1.61 CPU seconds. All 18,270 decisions from the smaller experiment agree.

The verifier takes the structures directly. It does not import any pair scores, labels or transformations from the programs under comparison. It uses the same Kabsch and two-residue ideas as the screening experiment, with checks on source-coordinate grids. A pair can pass only with an attained lower bound. A rejection requires an upper bound below the threshold. The ledger certified.csv.gz contains each unordered pair once, with its decision and first successful check. The summary gives process CPU seconds summed across shards after compilation, loading, source-grid preparation and JIT warm-up, excluding output. Shards of the same target recompute auxiliary arrays. This is the cost of a separate verification run over all pairs. It cannot be added to screening time as the incremental cost to finish undecided pairs.

- initial_pose records a checked superposition through a pivot or a direct Kabsch search, including weight updates as needed.
- spacing records an exclusion by internal distances. Checks include eight matchings, additional greedy matchings and fractional weights from an assignment.
- rotated_edges uses bounds over rotation regions.
- curvature uses bounds on individual residue contributions.
- stationary uses necessary conditions on the maximizing rigid motion.
- cover_10000 and cover_100000 refer to additional rigid-motion covers at two grid resolutions.
- rational_pose records additional exact checks for 1HS1 (7,21), 1ZIH (48,110) and 2L3E (130,132). The test compares rational numbers before any rounding for display.
- fine_stationary records the final rejection for 1ZIH (81,140), using the finer stationary cover.

To reproduce, run from the repository root with the original archive, a Python interpreter with Gemmi and NumPy for reading, and Python 3 with NumPy, SciPy and Numba for verification. Set the compiler to GCC with C++17 support. The loop below is serial for portability. In the reported run we grouped the 100 shards into 25 array tasks with four single-threaded processes each. Shards take every nth pair starting at the shard offset in lexicographic pair order for the target. The merge script checks the dimensions, uniqueness, coverage and agreement with the independently computed 18,270 decisions from the earlier 30-model subsets by file hash.

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
data=work/data
reader=python3
work=$(mktemp -d)
mkdir "$work/cert"
"$reader" -m benchmarks.full42_certprep "$data" "$work/cache" results/full42/models.csv
awk -F, 'BEGIN{print "sites,molecule"} NR>1{print $2",rna"}' results/review-1221/updates.csv > "$work/sites.csv"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_STATIONARY_ROTATION=1 benchmarks/rigid_search/relative.cpp -o "$work/stationary.so"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 benchmarks/rigid_search/certify.cpp -o "$work/rigid.so"
c++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_MAX_SITES=192 benchmarks/weight_curvature_native.cpp -o "$work/curvature.so"
python3 -m benchmarks.rotation_pool "$work/sites.csv" "$work/kern"
n=$(python3 -m benchmarks.full42_cert "$work")
for i in $(seq 0 $((n-1))); do
    python3 -m benchmarks.full42_cert "$work" "$i"
done
python3 -m benchmarks.full42_certcheck "$work"
~~~

## Finishing the last four pairs

The script full42_certcheck.py calls full42_certfinish.py on the four pairs left open. Each gets a multi-start search with whole-chain, contiguous and random triplet starts, and 128 weight updates. For each candidate pose, completion.csv records an integer quaternion (x,y,z,w) and a translation in units of 1e−12 Å. Coordinates are row vectors. Divide the quaternion matrix numerator from benchmarks.md_common_quartet.matrix by the squared quaternion norm and multiply the first coordinate matrix by the resulting rotation on the right. Use the decimal source coordinates as rationals. The score lower bound uses a lower bound on the distance scale d rounded down to a grid of 1e−12 Å. The approximate_lower column is for display only. Three exact lower bounds prove acceptance.

For the remaining 1ZIH pair the candidate score cannot establish a rejection. The stationary cover uses a finer grid (800,000 units/Å), up to 1,000,000 rotation nodes and translation depth 25. It excluded the entire feasible region after 3,380 rotation and 300,666 translation nodes. These four additional computations are timed separately in completion.csv, excluding input loading, library initialization and output. Add them to the cpu_s column in certified-summary.csv to obtain the full verification cost.

As a check on the finer resolution, the maximum centered radius of these two structures is below 12.39 Å. Multiplication by 800,000 gives less than 9,912,000, within the kernel's 10,000,000 coordinate limit even after rounding. The distance scale is 320,000 ticks, within its 1,000,000 limit. With GCC's undefined-behavior traps enabled the same pair gave the same exclusion and node counts. To repeat this check after the run above:

~~~bash
mkdir "$work/audit"
ln -s "$work/cache" "$work/audit/cache"
c++ -O3 -fsanitize=undefined -fsanitize-undefined-trap-on-error -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 -DMETRICTM_STATIONARY_ROTATION=1 benchmarks/rigid_search/relative.cpp -o "$work/audit/stationary.so"
python3 - "$work/audit" <<'PY'
from pathlib import Path
import sys
from benchmarks.full42_certfinish import finish
decision, details = finish(Path(sys.argv[1]), '1ZIH', 81, 140)
assert decision == ['R', 'fine_stationary']
print(details)
PY
~~~
