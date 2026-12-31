"""Streaming threshold search with four initial pivots and feature-sorted blocks."""
import argparse
from bisect import bisect_left
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.online_index import upper
from benchmarks.test_split import SEED, rna_scale, sites
from metrictm import fit, matching_features, two_point_penalty


class PivotBlocks:
    """The first P arrivals fix one routing feature and P pseudometric pivots.

    Blocks are kept sorted by a single segment length (and arrival ID on ties).
    A full block splits in half. Every filter sees identical block memberships.
    Bounds and thresholds in this exploratory benchmark are in float64.
    """
    def __init__(self, features, length, d, tau, capacity=8, pivots=4, mode="both"):
        if (features.ndim != 3 or length < 2 or capacity < 2 or pivots < 1
                or not np.isfinite(d) or d <= 0 or not 0 <= tau <= 1
                or mode not in ("box", "pivot", "both")):
            raise ValueError("invalid feature array or index parameters")
        self.features = features
        self.length, self.d, self.tau = length, d, tau
        self.radius = np.sqrt(1 - tau)
        self.capacity, self.pivots = capacity, pivots
        self.use_box, self.use_pivot = mode != "pivot", mode != "box"
        slots = 1 + len(features) // (capacity // 2)
        if self.use_box:
            self.lo = np.empty((slots, *features.shape[1:]))
            self.hi = np.empty_like(self.lo)
        if self.use_pivot:
            self.pdist = np.empty((len(features), pivots))
            self.pmin = np.empty((slots, pivots))
            self.pmax = np.empty_like(self.pmin)
        self.members = []
        self.ends, self.order = [], []
        self.filled = 0
        self.routing_axis = None
        self.cached_for = None
        self.pivot_queries = self.box_tests = self.pivot_tests = 0

    def _set_distances(self, ids):
        delta = np.abs(self.features[ids, None] - self.features[None, :self.pivots])
        losses = two_point_penalty(delta / self.d)
        self.pdist[ids] = np.sqrt(losses.sum(axis=-1).max(axis=-1) / self.length)
        self.pivot_queries += len(ids) * self.pivots

    def _cache_distances(self, i):
        if self.cached_for != i:
            self._set_distances(np.array([i]))
            self.cached_for = i

    def query(self, i):
        """Return candidate IDs, bulk-rejected count; query each new arrival once."""
        if i != self.filled or not 0 <= i < len(self.features):
            raise ValueError("query must address the next model before insertion")
        if i < self.pivots:
            return np.arange(i), 0
        groups = np.arange(len(self.members))
        if self.use_pivot:
            self._cache_distances(i)
            self.pivot_tests += len(groups)
            count = len(groups)
            gap = np.maximum(self.pmin[:count] - self.pdist[i], self.pdist[i] - self.pmax[:count])
            groups = groups[np.max(gap, axis=1) <= self.radius]
        if self.use_box and len(groups):
            self.box_tests += len(groups)
            value = self.features[i]
            low, high = self.lo[groups], self.hi[groups]
            gap = np.maximum(0, np.maximum(low - value, value - high))
            groups = groups[upper(gap, self.d, self.length) >= self.tau]
        ids = np.asarray([j for group in groups for j in self.members[group]], dtype=np.intp)
        return ids, i - len(ids)

    def _key(self, i):
        return self.features[i].flat[self.routing_axis], i

    def _rebuild(self, group, members):
        self.members[group] = members
        if self.use_box:
            values = self.features[members]
            self.lo[group], self.hi[group] = values.min(axis=0), values.max(axis=0)
        if self.use_pivot:
            distances = self.pdist[members]
            self.pmin[group], self.pmax[group] = distances.min(axis=0), distances.max(axis=0)

    def _insert_group(self, i):
        key = self._key(i)
        if not self.order:
            self.members.append([])
            self._rebuild(0, [i])
            self.order.append(0)
            self.ends.append(key)
            return
        slot = min(bisect_left(self.ends, key), len(self.ends) - 1)
        group = self.order[slot]
        ids = self.members[group]
        ids.append(i)
        if len(ids) > self.capacity:
            ids.sort(key=self._key)
            cut = len(ids) // 2
            other = len(self.members)
            self.members.append([])
            self._rebuild(group, ids[:cut])
            self._rebuild(other, ids[cut:])
            self.order.insert(slot + 1, other)
            self.ends[slot:slot+1] = [self._key(ids[cut-1]), self._key(ids[-1])]
        else:
            self.ends[slot] = max(self.ends[slot], key)
            if self.use_box:
                np.minimum(self.lo[group], self.features[i], out=self.lo[group])
                np.maximum(self.hi[group], self.features[i], out=self.hi[group])
            if self.use_pivot:
                np.minimum(self.pmin[group], self.pdist[i], out=self.pmin[group])
                np.maximum(self.pmax[group], self.pdist[i], out=self.pmax[group])

    def insert(self, i):
        if i != self.filled or not 0 <= i < len(self.features):
            raise ValueError("expected the next stream ID")
        if i + 1 == self.pivots:
            initial = np.arange(self.pivots)
            self.routing_axis = int(np.ptp(self.features[initial], axis=0).argmax())
            if self.use_pivot:
                self._set_distances(initial)
            for j in initial:
                self._insert_group(j)
        elif i >= self.pivots:
            if self.use_pivot:
                self._cache_distances(i)
            self._insert_group(i)
        self.filled += 1


def replay(coords, mode, capacity, pivots, tau):
    start = perf_counter()
    n, length = coords.shape[:2]
    d = rna_scale(length)
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length)[:length//2*2].reshape(-1, 2) for _ in range(8)])
    features = np.empty((n, *edges.shape[:2]))
    poses = np.empty_like(coords)
    index = None if mode == "scan" else PivotBlocks(features, length, d, tau, capacity, pivots, mode)
    tested = accepted = unresolved = 0
    insert_s = 0.
    digest = hashlib.sha256()
    for i in range(n):
        features[i] = matching_features(coords[i], edges)
        poses[i] = fit(coords[i], coords[0])
        ids = np.arange(i) if index is None else index.query(i)[0]
        passed = sites(poses[ids], poses[i], d).mean(axis=1) >= tau
        hits, others = ids[passed], ids[~passed]
        hi = upper(abs(features[others] - features[i]), d, length)
        deferred = others[hi >= tau]
        for subset in (hits, deferred):
            digest.update(np.asarray([len(subset)], dtype="<i8").tobytes())
            digest.update(np.sort(subset).astype("<i8", copy=False).tobytes())
        tested += len(ids)
        accepted += len(hits)
        unresolved += len(deferred)
        if index is not None:
            tick = perf_counter()
            index.insert(i)
            insert_s += perf_counter() - tick
    return dict(total_s=perf_counter()-start, insert_s=insert_s, pair_tests=tested,
                pivot_distances=index.pivot_queries if index else 0,
                pivot_block_tests=index.pivot_tests if index else 0,
                box_block_tests=index.box_tests if index else 0,
                bulk_rejected=n*(n-1)//2-tested, accepted=accepted, unresolved=unresolved,
                sha256=digest.hexdigest())


def pivot_diagnostics(coords, pivots, thresholds):
    """Untimed upper limit on pruning by these pivots, even with singleton blocks."""
    length = coords.shape[1]
    d = rna_scale(length)
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length)[:length//2*2].reshape(-1, 2) for _ in range(8)])
    features = np.stack([matching_features(x, edges) for x in coords])
    index = PivotBlocks(features, length, d, .8, pivots=pivots, mode="pivot")
    for i in range(0, len(coords), 64):
        index._set_distances(np.arange(i, min(i+64, len(coords))))
    values = index.pdist[pivots:]
    percentiles = np.quantile(values, [.05, .5, .95]) if values.size else [None]*3
    rows = []
    for tau in thresholds:
        radius = np.sqrt(1 - tau)
        pivot_pairs = other_pairs = 0
        for i in range(pivots, len(coords)):
            gap = np.abs(index.pdist[:i] - index.pdist[i]).max(axis=1)
            pivot_pairs += np.count_nonzero(gap[:pivots] > radius)
            other_pairs += np.count_nonzero(gap[pivots:] > radius)
        rows.append(dict(tau=tau, query_to_pivot_rejectable=pivot_pairs,
                         other_pairs_rejectable=other_pairs,
                         pivot_dist_p05=percentiles[0],
                         pivot_dist_median=percentiles[1], pivot_dist_p95=percentiles[2]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--size", type=int, default=1000)
    p.add_argument("--capacity", type=int, default=8)
    p.add_argument("--pivots", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--diagnostics", type=Path, help="optional untimed pairwise pivot-power CSV")
    p.add_argument("--tau", type=float, nargs="+", default=[.8])
    args = p.parse_args()
    if min(args.repeats, args.pivots) < 1 or args.size < args.pivots:
        p.error("need at least one repeat and enough arrivals to initialize the pivots")
    diagnostics = []
    with args.out.open("x", newline="") as stream:
        writer = None
        for path in args.inputs:
            with np.load(path) as data:
                coords = np.asarray(data["coords"], dtype=float)
            if args.size > len(coords) or not np.all(np.isfinite(coords)):
                raise ValueError(f"insufficient or invalid models in {path}")
            ids = np.random.default_rng(args.seed).permutation(len(coords))[:args.size]
            sample = coords[ids]
            if args.diagnostics:
                for entry in pivot_diagnostics(sample, args.pivots, args.tau):
                    diagnostics.append(dict(target=path.stem, n=args.size, seed=args.seed,
                                            pivots=args.pivots, **entry))
            for tau in args.tau:
                reference = None
                modes = ["scan", "box", "pivot", "both"]
                for rep in range(args.repeats):
                    for mode in modes[rep%4:] + modes[:rep%4]:
                        result = replay(sample, mode, args.capacity, args.pivots, tau)
                        if reference is None:
                            reference = result["sha256"]
                        if result["sha256"] != reference:
                            raise ValueError("per-pair decision mismatch")
                        row = dict(target=path.stem, n=args.size, length=coords.shape[1],
                                   seed=args.seed, tau=tau, pivots=args.pivots,
                                   capacity=args.capacity, repeat=rep, mode=mode, **result)
                        if writer is None:
                            writer = csv.DictWriter(stream, row.keys(), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
    if args.diagnostics:
        with args.diagnostics.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, diagnostics[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(diagnostics)


if __name__ == "__main__":
    main()
