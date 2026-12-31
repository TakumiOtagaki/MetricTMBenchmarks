"""Replay the score-interval stage for pairs that reached it in full42_cert.

After the cache and curvature.so steps in results/full42/verification.md:
    python3 -m benchmarks.full42_score_nodes "$work" --workers 4 > nodes.csv
Counts are visited boxes per pair, including the root. No timing is inferred.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import gzip
from pathlib import Path
import sys

import numpy as np

from benchmarks.curvature_catalogue import call
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.fractional_quantized import scale_upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    kernel = load_kernel(args.work / "curvature.so")
    pairs = defaultdict(list)
    with gzip.open("results/full42/certified.csv.gz", "rt") as ledger:
        for row in csv.DictReader(ledger):
            stage = row["stage"]
            if stage not in {"initial_pose", "spacing", "rotated_edges"}:
                pairs[row["target"]].append((int(row["i"]), int(row["j"]), stage))

    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["target", "length", "i", "j", "stage", "score_test", "nodes"])
    with ThreadPoolExecutor(args.workers) as pool:
        for target, jobs in sorted(pairs.items()):
            with np.load(args.work / "cache" / (target + ".npz")) as data:
                decimal = data["decimal"]
            grid = np.array([round(Fraction(str(c)) * 100000) for c in decimal.flat],
                            dtype=np.int64).reshape(decimal.shape)
            length = grid.shape[1]
            dhi = scale_upper(length, False, 100000)

            def replay(job):
                i, j, stage = job
                result, nodes, _, _ = call(kernel, grid[i], grid[j], dhi, dhi - 1, 256)
                if (result == "R") != (stage == "curvature"):
                    raise ValueError(f"Ledger mismatch at {target} {i} {j}")
                return target, length, i, j, stage, result, nodes

            output.writerows(pool.map(replay, jobs))


if __name__ == "__main__":
    main()
