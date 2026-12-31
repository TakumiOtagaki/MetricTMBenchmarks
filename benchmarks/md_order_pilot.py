"""Screen the same MD frames in deposited and shuffled order at three cutoffs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.online_index import IntervalGroups, upper
from benchmarks.test_split import SEED, fit as fit_pairs, refinement, rna_scale, sites
from metrictm import fit, matching_features


CUTOFFS = (0.8, 0.9, 0.95)


def screen_stream(coords, order, d, edges, pruning=None):
    n, length = coords.shape[:2]
    poses = np.empty_like(coords)
    features = np.empty((n, *edges.shape[:2]), dtype=np.float64)
    index = IntervalGroups(8, features) if pruning is not None else None
    if index:
        pruning.update({tau: 0 for tau in CUTOFFS})
    # This small pilot retains a triangular label table solely to verify that
    # changing arrival order preserves *each* decision under a common anchor.
    labels = np.empty((n * (n - 1) // 2, len(CUTOFFS)), dtype=np.uint8)
    adjacent = np.empty((n - 1, len(CUTOFFS)), dtype=np.uint8)
    for arrival, idx in enumerate(order):
        poses[arrival] = fit(coords[idx], coords[order[0]])
        features[arrival] = matching_features(coords[idx], edges)
        if not arrival:
            if index:
                index.insert(arrival)
            continue
        lower = sites(poses[:arrival], poses[arrival], d).mean(axis=1)
        high = upper(abs(features[:arrival] - features[arrival]), d, length)
        if (lower > high + 1e-12).any():
            raise ArithmeticError('Inverted score interval')
        prior = order[:arrival]
        a, b = np.minimum(prior, idx), np.maximum(prior, idx)
        pair = b * (b - 1) // 2 + a
        for col, tau in enumerate(CUTOFFS):
            state = np.where(lower >= tau, 1, np.where(high < tau, 2, 0))
            labels[pair, col] = state
            adjacent[arrival - 1, col] = state[-1]
            if index:
                keep = index.candidates(features[arrival], d, length, tau)
                remaining = np.zeros(arrival, dtype=bool)
                remaining[keep] = True
                if np.any((state != 2) & ~remaining):
                    raise ArithmeticError('Index discarded a pair retained by the direct scan')
                pruning[tau] += len(keep)
        if index:
            index.insert(arrival)
    if index:
        pruning['groups'] = len(index.members)
    return labels, adjacent


def fit_open_pairs(coords, d, labels):
    """Score only the union of pairs left open at any of the specified cutoffs."""
    b, a = np.tril_indices(len(coords), -1)
    indices = np.flatnonzero(np.any(labels == 0, axis=1))
    scores = np.full(len(labels), np.nan)
    weights = np.ones((1, coords.shape[1], 1))
    for start in range(0, len(indices), 64):
        ids = indices[start:start+64]
        x, y = coords[a[ids]], coords[b[ids]]
        initial = sites(fit_pairs(x, y, weights), y, d)
        scores[ids] = refinement(x, y, d, initial)
    return scores


def adk_frame_lags(path, labels, scores, n):
    """Separate adjacent frames from distant frames on the AdK-DIMS path."""
    later, earlier = np.tril_indices(n, -1)
    lag = later-earlier
    with path.open('w') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('min_lag', 'max_lag', 'tau', 'pairs', 'common_accepts',
                         'bound_rejects', 'extra_pose_accepts', 'still_unresolved'))
        low, high = 1, 1
        while low < n:
            mask = (lag >= low) & (lag <= high)
            for col, tau in enumerate(CUTOFFS):
                pending, accept, reject = np.bincount(labels[mask, col], minlength=3)
                extra = np.count_nonzero((labels[mask, col] == 0) & (scores[mask] >= tau))
                writer.writerow((low, min(high, n-1), tau, mask.sum(), accept, reject,
                                 extra, pending-extra))
            low, high = high+1, max(4, high*2)


def pilot(files, size, output, adk_lags=None, order_index=None):
    pruning_records = []
    with output.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('system,frames,sites,d_angstrom,order,seed,tau,pairs,accepted,rejected,unresolved,adjacent_pairs,adjacent_accepted,adjacent_rejected,adjacent_unresolved,additional_pose_accepts,unresolved_after_fit,adjacent_additional_pose_accepts'.split(','))
        for path in files:
            with np.load(path) as source:
                raw = source['coords']
                n = min(size, len(raw))
                ids = np.linspace(0, len(raw)-1, n, dtype=int)
                coords = raw[ids].astype(np.float64)
                length = coords.shape[1]
                d = (rna_scale(length) if str(source['molecule']) == 'rna'
                     else max(.5, 1.24 * np.cbrt(length-15)-1.8))
            rng = np.random.default_rng(SEED)
            edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1,2)
                              for _ in range(8)])
            expected = None
            for name, seed in [('deposited', None), ('shuffled', SEED), ('shuffled', SEED+1)]:
                order = np.arange(n)
                if seed is not None:
                    # Hold the reference fixed; only the order of other arrivals changes.
                    order[1:] = np.random.default_rng(seed).permutation(order[1:])
                pruning = {} if order_index else None
                labels, adjacent = screen_stream(coords, order, d, edges, pruning)
                if pruning:
                    for cutoff in CUTOFFS:
                        pruning_records.append(dict(system=path.stem, frames=n, order=name, seed=seed,
                            tau=cutoff, pairs=n*(n-1)//2, direct_pairs=pruning[cutoff],
                            skipped_by_group=n*(n-1)//2-pruning[cutoff], groups=pruning['groups']))
                if expected is None:
                    expected = labels
                    scores = fit_open_pairs(coords, d, labels)
                    if adk_lags and path.stem == 'adk_dims':
                        adk_frame_lags(adk_lags, labels, scores, n)
                else:
                    np.testing.assert_array_equal(expected, labels)
                x, y = np.minimum(order[:-1], order[1:]), np.maximum(order[:-1], order[1:])
                neighbors = y * (y-1) // 2 + x
                for col, tau in enumerate(CUTOFFS):
                    un, ac, re = np.bincount(labels[:, col], minlength=3)
                    aun, aac, are = np.bincount(adjacent[:, col], minlength=3)
                    extra = (labels[:, col] == 0) & (scores >= tau)
                    if np.any((labels[:, col] == 2) & (scores >= tau)):
                        raise ArithmeticError('Recovered pose contradicts a rejection')
                    writer.writerow([path.stem, n, length, d, name, seed, tau,
                                     len(labels), ac, re, un, len(adjacent), aac, are, aun, extra.sum(), un-extra.sum(),
                                     extra[neighbors].sum()])

    if order_index:
        with order_index.open('w') as f:
            writer = csv.DictWriter(f, pruning_records[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(pruning_records)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('inputs', nargs='+', type=Path)
    ap.add_argument('--size', type=int, default=1000)
    ap.add_argument('--adk-lags', type=Path)
    ap.add_argument('--order-index', type=Path)
    args = ap.parse_args()
    if args.size < 2:
        ap.error('--size must be at least two')
    pilot(args.inputs, args.size, args.output, args.adk_lags, args.order_index)
