"""Replay the GCAA scan's nearest observed threshold decisions with integer arithmetic."""
import argparse
import csv
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import metrictm as tm

from benchmarks.certificate_audit import transform
from benchmarks.fractional_boundary_replay import exact_bound
from benchmarks.test_split import SEED


def common_transform(x, y, anchor):
    rx, tx = transform(x, anchor)
    ry, ty = transform(y, anchor)
    return rx @ ry.T, (tx-ty) @ ry.T


def rational_witness(x, y, rot, trans):
    unit = 10**12
    a, b, c, w = map(int, np.rint(Rotation.from_matrix(rot).as_quat()*unit))
    norm = a*a + b*b + c*c + w*w
    mat = [[norm-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w)],
           [2*(a*b+c*w), norm-2*(a*a+c*c), 2*(b*c-a*w)],
           [2*(a*c-b*w), 2*(b*c+a*w), norm-2*(a*a+b*b)]]
    integer_t = tuple(map(int, np.rint(trans*unit)))
    t = [Fraction(v, unit) for v in integer_t]
    scale2 = Fraction(9, 100)
    score = Fraction(0)
    for u, v in zip(x, y):
        raw = [Fraction(float(z)) for z in u]
        delta = [sum(raw[h]*mat[h][k] for h in range(3))/norm + t[k]-Fraction(float(v[k]))
                 for k in range(3)]
        score += scale2/(scale2 + sum(z*z for z in delta))
    # Round the exact feasible score down to a short, reproducible fraction.
    score /= len(x)
    return score.numerator*10**15//score.denominator, 10**15, (a, b, c, w), integer_t


def certify_positives(coords, hits, output):
    """Store one rational proper rigid motion for each accepted frame pair."""
    with output.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('tau', 'frame1', 'frame2', 'stage', 'score_num', 'score_den',
                         'qx', 'qy', 'qz', 'qw', 'tx', 'ty', 'tz', 'translation_den'))
        for a, b, tau, method in sorted(hits):
            x, y = coords[a], coords[b]
            if method == 'common':
                rot, trans = common_transform(x, y, coords[0])
            else:
                pose = tm.fit(x, y)
                if method == 'reweighted':
                    for _ in range(10):
                        pose = tm.fit(x, y, (1+tm.squared_scaled(pose, y, .3))**-2)
                        if tm.score(pose, y, .3) >= tau:
                            break
                rot, trans = transform(x, pose)
            num, den, q, t = rational_witness(x, y, rot, trans)
            if Fraction(num, den) < Fraction(str(tau)):
                raise ArithmeticError(f'Could not certify {method} pair {a}, {b}')
            writer.writerow((tau, a, b, method, num, den, *q, *t, 10**12))


def replay(source, counts, output):
    with np.load(source) as archive:
        coords = archive['coords'].astype(float)
        if str(archive['molecule']) != 'rna' or coords.shape[1] != 8:
            raise ValueError('Expected eight GCAA residues')
    rng = np.random.default_rng(SEED)
    matchings = [rng.permutation(8).reshape(4, 2) for _ in range(8)]
    with counts.open() as original, output.open('w') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('tau', 'decision', 'frame1', 'frame2', 'float_bound',
                         'verified_bound_num', 'verified_bound_den'))
        for row in csv.DictReader(original):
            if row['mode'] != 'scan':
                continue
            cutoff = Fraction(row['tau'])
            for kind in ('reject', 'accept'):
                if not row[f'nearest_{kind}_frame1']:
                    continue
                a, b = (int(row[f'nearest_{kind}_frame{i}']) for i in (1, 2))
                if kind == 'accept':
                    num, den, _, _ = rational_witness(coords[a], coords[b],
                                                      *common_transform(coords[a], coords[b], coords[0]))
                    agrees = Fraction(num, den) >= cutoff
                else:
                    # Stored float32 coordinates have finite exact decimal expansions.
                    with localcontext() as ctx:
                        ctx.prec = 200
                        pair = [[[Decimal.from_float(float(z)) for z in site] for site in model]
                                for model in coords[[a, b]]]
                        bounds = [exact_bound(pair, {tuple(sorted(edge)): 2 for edge in edges}, False)
                                  for edges in matchings]
                    num, den = min(bounds, key=lambda term: Fraction(*term))
                    agrees = Fraction(num, den) < cutoff
                if not agrees:
                    raise AssertionError(f'Could not certify {kind} at {cutoff} for {a}, {b}')
                writer.writerow((row['tau'], kind, a, b, row[f'nearest_{kind}_bound'], num, den))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('counts', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    replay(args.source, args.counts, args.output)
