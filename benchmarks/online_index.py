"""Replay an RNA model stream. Compare flat and interval-group threshold screens."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.test_split import SEED, rna_scale, sites
from metrictm import fit, matching_features, two_point_penalty


class IntervalGroups:
    """Disjoint buckets, split along the widest feature at their median."""
    def __init__(self, capacity, features):
        self.capacity = capacity
        self.features = features
        self.members = []
        # Splitting a full bucket leaves each half at least capacity//2 full.
        slots = 1 + len(features) // (capacity // 2)
        self.low = np.empty((slots, *features.shape[1:]))
        self.high = np.empty_like(self.low)

    def replace(self, group, ids):
        values = self.features[ids]
        self.members[group] = ids
        self.low[group] = values.min(axis=0)
        self.high[group] = values.max(axis=0)

    def insert(self, i):
        value = self.features[i]
        count = len(self.members)
        if not count:
            self.members.append([i])
            self.low[0] = self.high[0] = value
            return
        # Route to the interval box requiring the least total expansion.
        expansion = np.maximum(np.maximum(self.low[:count]-value, value-self.high[:count]), 0)
        group = expansion.sum(axis=(1, 2)).argmin()
        ids = self.members[group]
        ids.append(i)
        lo, hi = self.low[group], self.high[group]
        np.minimum(lo, value, out=lo)
        np.maximum(hi, value, out=hi)
        if len(ids) > self.capacity:
            axis = (hi-lo).argmax()
            ordered = sorted(ids, key=lambda k: self.features[k].flat[axis])
            cut = len(ordered)//2
            self.replace(group, ordered[:cut])
            self.members.append([])
            self.replace(count, ordered[cut:])

    def candidates(self, value, d, length, tau):
        count = len(self.members)
        gap = np.maximum(np.maximum(self.low[:count]-value, value-self.high[:count]), 0)
        keep = upper(gap, d, length) >= tau
        ids = [i for group in np.flatnonzero(keep) for i in self.members[group]]
        return np.asarray(ids, dtype=int)


def upper(gap, d, length):
    return 1-two_point_penalty(gap/d).sum(axis=2).max(axis=1)/length


def replay(coords, seed, capacity, tau):
    start = perf_counter()
    n, length, _ = coords.shape
    d = rna_scale(length)
    rng = np.random.default_rng(seed)
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2)
                      for _ in range(8)])
    features = np.empty((n, *edges.shape[:2]))
    poses = np.empty_like(coords)
    groups = IntervalGroups(capacity, features) if capacity else None
    digest = hashlib.sha256()
    tested = accepted = unresolved = 0
    insert_seconds = 0.
    for i, query in enumerate(coords):
        value = matching_features(query, edges)
        pose = fit(query, coords[0])
        if i:
            ids = groups.candidates(value, d, length, tau) if groups else np.arange(i)
            tested += len(ids)
            # 0 = rejected, 1 = accepted by common pose, 2 = unresolved.
            states = np.zeros(i, dtype=np.uint8)
            accept = sites(poses[ids], pose, d).mean(axis=1) >= tau
            states[ids[accept]] = 1
            other = ids[~accept]
            high = upper(abs(features[other]-value), d, length)
            states[other[high >= tau]] = 2
            accepted += accept.sum()
            unresolved += np.count_nonzero(states == 2)
            digest.update(states.tobytes())
        features[i], poses[i] = value, pose
        if groups:
            tick = perf_counter()
            groups.insert(i)
            insert_seconds += perf_counter()-tick
    seconds = perf_counter()-start
    return dict(tested=tested, skipped=n*(n-1)//2-tested, accepted=accepted,
                unresolved=unresolved, groups=len(groups.members) if groups else 0,
                insert_seconds=round(insert_seconds,6), seconds=round(seconds,6),
                sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--size', type=int, default=1000)
    parser.add_argument('--capacity', type=int, default=8)
    parser.add_argument('--orders', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if min(args.size,args.capacity)<2 or min(args.orders,args.repeats)<1:
        parser.error('size/capacity must be at least two and orders/repeats positive')
    with args.output.open('w', newline='') as f:
        writer = None
        for path in args.inputs:
            with np.load(path) as data:
                coords = np.asarray(data['coords'], dtype=np.float64)
            if len(coords)<args.size or not np.isfinite(coords).all():
                raise ValueError(f'invalid or insufficient coordinates: {path}')
            for order in range(args.orders):
                order_seed = SEED+order
                stream = coords[np.random.default_rng(order_seed).permutation(len(coords))[:args.size]]
                reference = None
                for rep in range(args.repeats):
                    policies = [0, args.capacity]
                    for cap in (policies[::-1] if (order+rep)%2 else policies):
                        stats = replay(stream, SEED, cap, .8)
                        if reference is not None and reference != stats['sha256']:
                            raise AssertionError('different per-query per-model decisions')
                        reference = stats['sha256']
                        row = dict(target=path.stem, n=len(stream), length=stream.shape[1],
                                   order_seed=order_seed, repeat=rep, capacity=cap, **stats)
                        if writer is None:
                            writer = csv.DictWriter(f, row, lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()


if __name__ == '__main__':
    main()
