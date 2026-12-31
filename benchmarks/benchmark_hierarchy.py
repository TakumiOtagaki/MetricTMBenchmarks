"""Replay identical insert/query streams with alternative subtree tests."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.hierarchical_index import Hierarchy
from benchmarks.online_index import IntervalGroups, upper
from benchmarks.test_split import SEED, rna_scale, sites
from metrictm import fit, matching_features


def replay(coords, d, tau, capacity, mode):
    start = perf_counter()
    n, length = coords.shape[:2]
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2) for _ in range(8)])
    features = np.empty((n, *edges.shape[:2]))
    poses = np.empty_like(coords)
    tree = None
    if mode == 'flat':
        tree = IntervalGroups(capacity, features)
    elif mode != 'scan':
        tree = Hierarchy(capacity, features, poses, d, tau, mode)
    digest = hashlib.sha256()
    bulk_accept = bulk_reject = visits = accepted = unresolved = 0
    insert_s = feature_s = 0.
    latency = []
    for i, query in enumerate(coords):
        tick = perf_counter()
        features[i] = matching_features(query, edges)
        poses[i] = fit(query, coords[0])
        ready = perf_counter()
        feature_s += ready - tick
        takes = np.empty(0, dtype=np.intp)
        if mode == 'scan':
            ids = np.arange(i)
        elif mode == 'flat':
            visits += len(tree.members)
            ids = tree.candidates(features[i], d, length, tau)
            bulk_reject += i - len(ids)
        else:
            ids, takes, nreject, nvisited = tree.query(i)
            bulk_accept += len(takes)
            bulk_reject += nreject
            visits += nvisited
            assert len(ids) + len(takes) + nreject == i
        passed = sites(poses[ids], poses[i], d).mean(axis=1) >= tau
        direct = ids[passed]
        other = ids[~passed]
        hi = upper(abs(features[other] - features[i]), d, length)
        deferred = other[hi >= tau]
        found = np.concatenate((takes, direct))
        accepted += len(found)
        unresolved += len(deferred)
        # Compare all per-pair labels without enumerating a bulk-rejected subtree.
        for subset in (found, deferred):
            digest.update(np.asarray([len(subset)], dtype='<i8').tobytes())
            digest.update(np.sort(subset).astype('<i8', copy=False).tobytes())
        done = perf_counter()
        latency.append(done - ready)
        if tree is not None:
            tree.insert(i)
        insert_s += perf_counter() - done
    pairs = n * (n-1) // 2
    total_s = perf_counter() - start
    return dict(total_s=total_s, feature_s=feature_s, insert_s=insert_s,
                query_s=sum(latency), p95_query_ms=1000*np.percentile(latency, 95),
                pairs=pairs, pair_tests=pairs-bulk_accept-bulk_reject,
                node_tests=visits, bulk_accepted=bulk_accept, bulk_rejected=bulk_reject,
                accepted=accepted, rejected=pairs-accepted-unresolved, unresolved=unresolved,
                sha256=digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('inputs', type=Path, nargs='+')
    p.add_argument('--size', type=int, default=1000)
    p.add_argument('--modes', nargs='+', choices=['scan','flat','box','metric','hybrid'],
                   default=['scan','flat','box','metric','hybrid'])
    p.add_argument('--capacity', type=int, default=8)
    p.add_argument('--orders', type=int, default=1)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--tau', type=float, default=.8)
    p.add_argument('--protein', nargs='*', default=['T1284'], help='protein input stems')
    args = p.parse_args()
    if min(args.size,args.capacity)<2 or min(args.orders,args.repeats)<1 or not 0<=args.tau<=1:
        p.error('invalid size, capacity, repeat count or threshold')
    with args.output.open('x', newline='') as stream:
        writer = None
        for path in args.inputs:
            with np.load(path) as archive:
                coords = np.asarray(archive['coords'], dtype=float)
            if args.size>len(coords) or not np.isfinite(coords).all():
                raise ValueError(f'insufficient or nonfinite coordinates: {path}')
            length = coords.shape[1]
            d = max(.5, 1.24*np.cbrt(length-15)-1.8) if path.stem in args.protein else rna_scale(length)
            for order in range(args.orders):
                perm = np.random.default_rng(SEED+order).permutation(len(coords))[:args.size]
                sample = coords[perm]
                reference = None
                for rep in range(args.repeats):
                    modes = args.modes.copy()
                    shift = (order+rep) % len(modes)
                    for mode in modes[shift:] + modes[:shift]:
                        result = replay(sample, d, args.tau, args.capacity, mode)
                        if reference is None:
                            reference = result['sha256']
                        if result['sha256'] != reference:
                            raise ValueError(f'pair decision mismatch: {path}, {mode}')
                        row = dict(target=path.stem,n=args.size,length=length,d=d,tau=args.tau,
                                   capacity=args.capacity,seed=SEED+order,rep=rep,mode=mode,**result)
                        if writer is None:
                            writer=csv.DictWriter(stream, row, lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()


if __name__ == '__main__':
    main()
