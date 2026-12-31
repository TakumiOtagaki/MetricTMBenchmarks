"""Compare four fixed pivots using eight matchings and full fractional matching."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for
from benchmarks.pivot_index import PivotBlocks
from benchmarks.test_split import SEED, rna_scale
from metrictm import matching_features, two_point_penalty


def distances(coords, count):
    n, length = coords.shape[:2]
    d = rna_scale(length)
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2) for _ in range(8)])
    start = perf_counter()
    routing = np.stack([matching_features(x, edges) for x in coords])
    fixed = np.stack([np.sqrt(two_point_penalty(abs(routing - p)/d).sum(axis=-1).max(axis=-1)/length)
                      for p in routing[:count]], axis=1)
    fixed_s = perf_counter() - start
    start = perf_counter()
    full = EdgeSet(length, full_edges(length))
    piv = full.features(coords[:count])
    left, right = full.edges.T
    frac = np.empty((n, count))
    weights = np.zeros((length, length))
    for i, x in enumerate(coords):
        for j, penalties in enumerate(penalties_for(full.features(x), piv, d)):
            weights[left, right] = weights[right, left] = penalties
            rows, cols = linear_sum_assignment(weights, maximize=True)
            frac[i, j] = np.sqrt(weights[rows, cols].sum()/(2*length))
    frac_s = perf_counter() - start
    if np.min(frac-fixed) < -1e-12:
        raise AssertionError("fractional distance below fixed-eight distance")
    return routing, fixed, frac, fixed_s, frac_s


def compare(routing, fixed, frac, tau, length):
    n, count = fixed.shape
    radius = np.sqrt(1-tau)
    # Reuse identical online block memberships and routing from the original control.
    index = PivotBlocks(routing, length, 1., tau, pivots=count, mode="box")
    totals = np.zeros((3, 3), dtype=int)
    for i in range(n):
        if i >= count:
            single = [abs(a[:i] - a[i]).max(axis=1) > radius for a in (fixed, frac)]
            both = single[0] | single[1]
            for k, rejected in enumerate([*single, both]):
                totals[k, 0] += rejected[:count].sum()
                totals[k, 1] += rejected[count:].sum()
            groups = index.members
            for ids in groups:
                flags = []
                for a in (fixed, frac):
                    values = a[ids]
                    gap = np.maximum(values.min(axis=0)-a[i], a[i]-values.max(axis=0))
                    flags.append(gap.max() > radius)
                totals[:, 2] += len(ids) * np.array([*flags, any(flags)])
        index.insert(i)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    a = p.parse_args()
    fields = ["target", "policy", "tau", "n", "length", "pivots", "seed", "pivot_pairs",
              "nonpivot_pairs", "bulk_pairs", "distance_p05", "distance_median", "distance_p95",
              "feature_and_pivot_distance_s"]
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for path in a.inputs:
            with np.load(path) as data:
                all_coords = data["coords"]
            ids = np.random.default_rng(SEED).permutation(len(all_coords))[:1000]
            x = np.array(all_coords[ids], dtype=float)
            routing, fixed, frac, fixed_s, frac_s = distances(x, 4)
            for tau in (.8, .95):
                totals = compare(routing, fixed, frac, tau, x.shape[1])
                for k, (label, arr, cost) in enumerate((("fixed8", fixed, fixed_s),
                                                         ("fractional", frac, frac_s),
                                                         ("either", None, fixed_s+frac_s))):
                    q = np.quantile(arr[4:], [.05,.5,.95]) if arr is not None else [""]*3
                    w.writerow(dict(zip(fields, [path.stem, label, tau, len(x), x.shape[1], 4,
                                                 SEED, *totals[k], *q, cost])))
                f.flush()


if __name__ == "__main__":
    main()
