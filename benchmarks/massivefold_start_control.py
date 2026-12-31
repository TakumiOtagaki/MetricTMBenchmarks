"""Compare fixed-correspondence starts at 0.8 on a seeded T1284 subpool."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import transform
from benchmarks.test_split import fit, sites, refinement
from benchmarks.verify_witnesses import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--models', type=int, default=150)
    parser.add_argument('--minimum-single', type=float, default=0)
    args = parser.parse_args()
    with np.load(args.cache) as pool:
        ids = np.sort(np.random.default_rng(1215).choice(len(pool['coords']), args.models, replace=False))
        xyz, names = pool['coords'][ids], pool['names'][ids]
    length = xyz.shape[1]
    assert length == 120
    scale = 1.24 * np.cbrt(length - 15) - 1.8
    dlo = Fraction(40499, 10000)
    assert ((dlo + Fraction(18, 10)) / Fraction(124, 100))**3 < length - 15
    print(scan(xyz, ids, names, scale, dlo, args.out, args.minimum_single))


def scan(xyz, ids, names, scale, dlo, output, minimum_single=0):
    length = xyz.shape[1]
    ii, jj = np.triu_indices(len(ids), 1)
    hits = rescues = tested = 0
    with output.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('i j model_i model_j single10 single200 lower_num lower_den qx qy qz qw tx ty tz'.split())
        for k in range(0, len(ii), 96):
            a, b = ii[k:k+96], jj[k:k+96]
            x, y = xyz[a], xyz[b]
            pose = fit(x, y, np.ones((1, length, 1)))
            single = refinement(x, y, scale, sites(pose, y, scale))
            hits += np.count_nonzero(single >= .8)
            tested += np.count_nonzero((single >= minimum_single) & (single < .8))
            best = single.copy()
            placed = pose.copy()
            for start in np.linspace(0, length-length//2, 4, dtype=int):
                active = np.flatnonzero((best < .8) & (single >= minimum_single))
                if not len(active):
                    break
                w = np.zeros((1, length, 1))
                w[:, start:start+length//2] = 1
                z = fit(x[active], y[active], w)
                for step in range(11):
                    values = sites(z, y[active], scale)
                    attained = values.mean(axis=1)
                    better = attained > best[active]
                    placed[active[better]] = z[better]
                    best[active] = np.maximum(best[active], attained)
                    if step < 10:
                        z = fit(x[active], y[active], values[:,:,None]**2)
            for t in np.flatnonzero((single < .8) & (best >= .8)):
                r, tr = transform(x[t], placed[t])
                qt = [*np.rint(Rotation.from_matrix(r).as_quat()*1000000).astype(int),
                      *np.rint(tr*10000).astype(int)]
                params = dict(zip('qx qy qz qw tx ty tz'.split(), qt))
                px, py = ([[Fraction(str(float(v))) for v in row] for row in points] for points in (x[t], y[t]))
                lower = replay(px, py, params, dlo)
                if lower < Fraction(4, 5):
                    continue
                z = pose[t:t+1]
                for _ in range(200):
                    z = fit(x[t:t+1], y[t:t+1], sites(z, y[t:t+1], scale)[:,:,None]**2)
                long = sites(z, y[t:t+1], scale).mean()
                writer.writerow([ids[a[t]], ids[b[t]], names[a[t]], names[b[t]], single[t], long,
                                 lower.numerator, lower.denominator, *qt])
                rescues += 1
    return dict(models=len(ids), pairs=len(ii), single_hits=int(hits), retested=int(tested), new_verified=rescues)
if __name__ == '__main__':
    main()
