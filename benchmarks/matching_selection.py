"""Select eight disjoint-site matchings with a fixed per-target calibration budget."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.test_split import SEED, fit, matching, refinement, rna_scale, sites
from metrictm import two_point_penalty


def distances(coords, edges):
    return np.linalg.norm(coords[:, edges[..., 0]] - coords[:, edges[..., 1]], axis=-1)


def choose(training, seed, selected):
    length = training.shape[1]
    rng = np.random.default_rng(seed)
    count = 32 if selected else 8
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2)
                      for _ in range(count)])
    if not selected:
        return edges, list(range(8))
    i, j = np.triu_indices(len(training), 1)
    features = distances(training, edges)
    d = rna_scale(length)
    # Evaluate one candidate at a time to bound scratch space.
    hits = np.stack([1-two_point_penalty(abs(col[i]-col[j])/d).sum(axis=1)/length < .8
                     for col in features.transpose(1, 0, 2)])
    picks = []
    available = np.ones(count, dtype=bool)
    for _ in range(8):
        gains = np.where(available, hits.sum(axis=1), -1)
        k = int(gains.argmax())
        picks.append(k)
        available[k] = False
        hits[:, hits[k].copy()] = False
    return edges[picks], picks


def measure(training, coords, seed, selected):
    start = perf_counter()
    edges, picks = choose(training, seed, selected)
    after_choice = perf_counter()
    n, length, _ = coords.shape
    d = rna_scale(length)
    weights = np.ones((1, length, 1))
    poses = fit(coords, training[:1], weights)
    features = distances(coords, edges)
    left, right = np.triu_indices(n, 1)
    states = np.zeros(len(left), np.int8)
    fits = 0
    for pos in range(0, len(left), 512):
        i, j = left[pos:pos+512], right[pos:pos+512]
        block = states[pos:pos+len(i)]
        block[sites(poses[i], poses[j], d).mean(axis=1) >= .8] = 1
        ids = np.flatnonzero(block == 0)
        high = matching(features, i[ids], j[ids], d, length)
        block[ids[high < .8]] = -1
        ids = ids[high >= .8]
        fits += len(ids)
        if len(ids):
            x, y = coords[i[ids]], coords[j[ids]]
            initial = sites(fit(x, y, weights), y, d)
            lower = initial.mean(axis=1)
            refine = lower < .8
            if refine.any():
                lower[refine] = refinement(x[refine], y[refine], d, initial[refine])
            block[ids[lower >= .8]] = 1
    elapsed = perf_counter()-start
    return states, dict(picks=' '.join(map(str,picks)), fits=fits,
                        rejected=int((states == -1).sum()), accepted=int((states == 1).sum()),
                        choice_s=after_choice-start, total_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    args = parser.parse_args()
    with args.output.open('w', newline='') as out:
        writer = None
        for path in args.inputs:
            with np.load(path) as data:
                coords = data['coords']
            order = np.random.default_rng(SEED).permutation(len(coords))
            if len(coords) < 996:
                raise ValueError('three disjoint 332-model splits required')
            for split, ids in enumerate(order[:996].reshape(3, 332)):
                training, test = coords[ids[:32]], coords[ids[32:]]
                for rep in range(3):
                    runs = {}
                    for selected in ([False, True] if (split+rep)%2==0 else [True, False]):
                        runs[selected] = measure(training, test, SEED+split, selected)
                    baseline, learned = (runs[k][0] for k in (False, True))
                    if not np.array_equal(baseline == 1, learned == 1):
                        raise ArithmeticError('inconsistent feasible acceptances')
                    for selected, (states, stats) in runs.items():
                        row = dict(target=path.stem, split=split, repeat=rep,
                                   policy='selected' if selected else 'random',
                                   gained=int(((states == -1) & (baseline != -1)).sum()),
                                   lost=int(((states != -1) & (baseline == -1)).sum()), **stats)
                        if writer is None:
                            writer = csv.DictWriter(out, row, lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                    out.flush()


if __name__ == '__main__':
    main()
