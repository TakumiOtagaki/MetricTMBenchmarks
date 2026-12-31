"""Single-query costs on synthetic cached features. Writes CSV to stdout."""
import csv
import sys
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.pseudometric import MatchingGeometry
from benchmarks.test_split import SEED


def main():
    rng = np.random.default_rng(SEED)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["length", "models", "matchings", "distinct_edges", "operation",
                     "median_ms", "repeats", "seed", "numpy"])
    for length in (32, 120):
        n = 1000
        coords = rng.normal(size=(n, length, 3))
        edges = [rng.permutation(length).reshape(-1,2) for _ in range(8)]
        g = MatchingGeometry(length, 1, edges)
        f = g.features(coords)
        groups = f.reshape(125, 8, -1)
        low, high = groups.min(1), groups.max(1)
        jobs = {
            "extract_1000": lambda: g.features(coords),
            "query_1000_models": lambda: g.distance(f[0], f),
            "query_125_boxes": lambda: g.box_lower_bound(f[0], low, high),
        }
        for name, work in jobs.items():
            work()
            times = []
            for _ in range(7):
                start = perf_counter()
                work()
                times.append(1000*(perf_counter()-start))
            writer.writerow([length, n, 8, len(g.edges), name, f"{median(times):.4f}",
                             len(times), SEED, np.__version__])


if __name__ == "__main__":
    main()
