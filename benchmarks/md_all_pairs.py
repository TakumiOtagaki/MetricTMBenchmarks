"""Screen the entire deposited GCAA archive and audit every threshold decision."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.hierarchical_index import Hierarchy
from benchmarks.md_fixed_queries import encode, fit_report
from benchmarks.online_index import IntervalGroups, upper
from benchmarks.test_split import SEED, rna_scale, sites


def compare(source, destination, limit=None, modes=('flat', 'scan', 'box'), reference=None):
    if limit is not None and limit < 2:
        raise ValueError('Need at least two frames')
    with np.load(source) as data:
        if str(data['molecule']) != 'rna' or data['coords'].shape[1:] != (8, 3):
            raise ValueError('Expected the GCAA RNA archive')
        coords = data['coords'][:limit].astype(np.float64)
    taus = (.8, .95)
    n, length = coords.shape[:2]
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length).reshape(-1, 2) for _ in range(8)])
    poses, features = encode(coords, coords[0], edges)
    prep = perf_counter()-start
    d = rna_scale(length)
    expected_hashes = {}
    witness_mode = 'flat' if 'flat' in modes else ('box' if 'box' in modes else None)
    positive_pairs = []
    if reference:
        with reference.open() as records:
            expected_hashes = {float(row['tau']): row['sha256'] for row in csv.DictReader(records)
                               if row['mode'] == 'scan' and int(row['frames']) == n}
        if set(expected_hashes) != set(taus):
            raise ValueError('Reference scan is incomplete')
    with destination.open('w') as out:
        writer = None
        for mode in modes:
            start = perf_counter()
            index = None
            if mode == 'flat':
                index = IntervalGroups(8, features)
            elif mode == 'box':
                index = Hierarchy(8, features, poses, d, taus[0], 'box')
            insert_s = perf_counter()-start if index else 0.
            hashes = [hashlib.sha256() for _ in taus]
            counts = np.zeros((len(taus), 2), dtype=np.int64)
            open_ids = [[] for _ in taus]
            checked, boundary_audit_s = 0, 0.
            nearest_reject = [(-np.inf, -1, -1) for _ in taus]
            nearest_accept = [(np.inf, -1, -1) for _ in taus]
            for i, (value, pose) in enumerate(zip(features, poses)):
                if index:
                    if mode == 'flat':
                        ids = index.candidates(value, d, length, taus[0])
                    else:
                        ids, bulk_accept, bulk_reject, _ = index.query(i)
                        if len(bulk_accept) or len(ids)+bulk_reject != i:
                            raise AssertionError('Invalid box-tree result')
                    values, old_poses = features[ids], poses[ids]
                else:
                    ids = np.arange(i)
                    values, old_poses = features[:i], poses[:i]
                checked += len(ids)
                lower = sites(old_poses, pose, d).mean(axis=1)
                high = upper(np.abs(values - value), d, length)
                if np.any(lower > high+1e-12):
                    raise ArithmeticError(f'Inverted score interval for frame {i}')
                for j, tau in enumerate(taus):
                    yes = np.sort(ids[lower >= tau])
                    pending = np.sort(ids[(lower < tau) & (high >= tau)])
                    counts[j] += (len(yes), len(pending))
                    if mode == 'scan':
                        tick = perf_counter()
                        # Retain the closest observed floating-point decisions
                        # on the decided side of each cutoff for independent replay.
                        rejected = high < tau
                        if np.any(rejected):
                            idx = np.argmax(np.where(rejected, high, -np.inf))
                            if high[idx] > nearest_reject[j][0]:
                                nearest_reject[j] = high[idx], int(ids[idx]), i
                        if len(yes):
                            idx = np.argmin(np.where(lower >= tau, lower, np.inf))
                            if lower[idx] < nearest_accept[j][0]:
                                nearest_accept[j] = lower[idx], int(ids[idx]), i
                        boundary_audit_s += perf_counter()-tick
                    for group in (yes, pending):
                        hashes[j].update(np.asarray([len(group)], dtype='<i8').tobytes())
                        hashes[j].update(group.astype('<i8', copy=False).tobytes())
                    if mode == witness_mode:
                        positive_pairs.extend((int(k), i, tau, 'common') for k in yes)
                        open_ids[j].append(pending)
                if index:
                    tick = perf_counter()
                    index.insert(i)
                    insert_s += perf_counter()-tick
                if (i+1) % 5000 == 0:
                    print(f'{mode}: {i+1}/{n} frames', flush=True)
            elapsed = perf_counter()-start
            for j, tau in enumerate(taus):
                digest = hashes[j].hexdigest()
                extra = dict(kabsch_accepts='', additional_reweighted_accepts='', still_unresolved='')
                fit_s = ''
                if expected_hashes.setdefault(tau, digest) != digest:
                    raise AssertionError(f'Pair classification differs at {tau}')
                if mode == witness_mode:
                    if tau == .8:
                        first = np.concatenate(open_ids[j]).astype(np.int32)
                        second = np.repeat(np.arange(n, dtype=np.int32), [len(ids) for ids in open_ids[j]])
                        np.savez_compressed(destination.with_suffix('.open.npz'), first=first, second=second)
                    tick = perf_counter()
                    extra = fit_report(None, coords, coords, open_ids[j], d, tau, positive_pairs)
                    fit_s = perf_counter()-tick
                accepted, pending = counts[j]
                pairs = n*(n-1)//2
                row = dict(system='gcaa', frames=n, pairs=pairs, tau=tau, mode=mode,
                           direct_pairs=checked, accepted=accepted, rejected=pairs-accepted-pending,
                           unresolved=pending, kabsch_accepts=extra['kabsch_accepts'],
                           additional_reweighted_accepts=extra['additional_reweighted_accepts'],
                           still_unresolved=extra['still_unresolved'], db_encoding_s=prep,
                           both_cutoffs_screen_and_index_s=elapsed-boundary_audit_s,
                           boundary_audit_s=boundary_audit_s, index_build_s=insert_s,
                           fit_s=fit_s, sha256=digest)
                for kind, values in [('reject', nearest_reject[j]), ('accept', nearest_accept[j])]:
                    score, a, b = values
                    row[f'nearest_{kind}_bound'] = score if a >= 0 else ''
                    row[f'nearest_{kind}_frame1'] = a if a >= 0 else ''
                    row[f'nearest_{kind}_frame2'] = b if a >= 0 else ''
                if writer is None:
                    writer = csv.DictWriter(out, row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                out.flush()

    if witness_mode:
        from benchmarks.md_boundary_audit import certify_positives
        certify_positives(coords, positive_pairs, destination.with_suffix('.accepted.csv'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--modes', choices=['scan', 'flat', 'box'], nargs='+', default=['flat', 'scan', 'box'])
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    compare(args.source, args.output, args.limit, args.modes, args.reference)
