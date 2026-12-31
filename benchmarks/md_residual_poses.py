"""Tighten certified bounds on the full GCAA archive after fractional matching."""
import argparse
import csv
import gzip
import hashlib
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_matching import full_edges
from benchmarks.md_boundary_audit import rational_witness
from benchmarks.md_exact_residual import DYADIC, distance_grids
from benchmarks.md_trimmed import excluded, impossible_subset, trimmed_allowance
from benchmarks.remaining_poses import poses
from benchmarks.residual_cut import bound

SCALE_HI = (3*DYADIC+9)//10
MASKS = np.array([[i in ids for i in range(8)] for ids in combinations(range(8), 3)]
                 + [[True]*8], dtype=np.float64)


def explore(x, y):
    """All 56 three-site Kabsch starts and a uniform fit, each with at most 32 updates."""
    weights = MASKS
    previous = np.full(len(weights), -np.inf)
    best = 0.
    for _ in range(33):
        rot, trans = poses(x, y, weights)
        delta = (x @ rot + trans[:, None] - y)/.3
        site = 1./(1.+np.sum(delta*delta, axis=2))
        scores = site.mean(axis=1)
        k = int(np.argmax(scores))
        best = max(best, float(scores[k]))
        if scores[k] >= .8:
            num, den, q, t = rational_witness(x, y, rot[k], trans[k])
            if 5*num >= 4*den:
                return best, (num, den, *q, *t)
        active = scores > previous+1e-10
        if not np.any(active):
            break
        previous = scores[active]
        weights = site[active]**2
    return best, None


def run(source, coarse, floating_open, input_witnesses, outdir):
    with np.load(source) as z:
        coords = z['coords'].astype(float)
    n = len(coords)
    with np.load(coarse) as z:
        a, b = z['first'], z['second']
        keep = z['fractional_open']
        upper_num, upper_den = z['upper_num'], int(z['upper_den'])
    with np.load(floating_open) as z:
        float_ids = z['first'].astype(np.int64)+n*z['second'].astype(np.int64)
    codes = a.astype(np.int64)+n*b.astype(np.int64)
    if not np.all(np.isin(float_ids, codes, assume_unique=True)):
        raise ArithmeticError('Floating initial residual absent from conservative initial roster')
    with input_witnesses.open() as source_witness:
        positive_rows = [row for row in csv.DictReader(source_witness) if Fraction(row['tau'])==Fraction(4,5)]
    known = {int(row['frame1'])+n*int(row['frame2']) for row in positive_rows}
    if not known <= set(codes[keep].tolist()):
        raise ArithmeticError('Fractional certificate contradicts a feasible pose')
    labels = np.full(len(a), 'fractional', dtype='<U14')
    grid = np.rint(coords*DYADIC).astype(np.int64).astype(object)
    np.testing.assert_array_equal(grid.astype(float)/DYADIC, coords)
    tick = perf_counter()
    for ix in np.flatnonzero(keep):
        failure = excluded(grid[a[ix]], grid[b[ix]])
        labels[ix] = failure or 'pending'
    trim_time = perf_counter()-tick
    fine, _ = distance_grids(coords, full_edges(8))
    upper_edges = np.triu_indices(8, 1)
    tick = perf_counter()
    for ix in np.flatnonzero(labels == 'pending'):
        gaps = np.zeros((8,8), dtype=np.int64)
        gaps[upper_edges] = np.maximum(0, np.abs(fine[a[ix]]-fine[b[ix]])-1)
        gaps += gaps.T
        num, den, _ = bound(gaps, SCALE_HI)
        if 5*num > den:
            labels[ix] = 'residual_cut'
    cut_time = perf_counter()-tick
    candidate = np.flatnonzero(labels == 'pending')
    # An exact 0.8 rejection also excludes 0.95. For the remaining fractional
    # upper bounds at or above 0.95, the cost budget 0.4 bounds untrimmed SSE.
    high95 = 20*upper_num >= 19*upper_den
    possible95 = np.flatnonzero(high95 & (labels == 'pending'))
    allowed95 = trimmed_allowance(8, 0, Fraction(19,20))*Fraction(9,100)
    failed95 = [int(ix) for ix in possible95
                if impossible_subset(grid[a[ix]], grid[b[ix]], np.arange(8), allowed95)]
    with (outdir/'cutoff95.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('archive_pairs','fractional_upper_at_least_095','after_080_trim_and_flow',
                         'rejected_by_8site_sse','not_yet_excluded'))
        writer.writerow((n*(n-1)//2, high95.sum(), len(possible95), len(failed95),
                         len(possible95)-len(failed95)))
    if not known <= set(codes[candidate].tolist()):
        raise ArithmeticError('Trim or flow contradicts a concrete prior pose')
    closest = np.full(len(a), np.nan)
    tick = perf_counter()
    for ix in candidate:
        if int(codes[ix]) in known:
            labels[ix] = 'prior_pose'
            continue
        score, witness = explore(coords[a[ix]], coords[b[ix]])
        closest[ix] = score
        if witness is None:
            continue
        num, den, qx, qy, qz, qw, tx, ty, tz = witness
        if num*upper_den > int(upper_num[ix])*den:
            raise ArithmeticError('Exact lower exceeds certified upper')
        labels[ix] = 'new_pose'
        positive_rows.append(dict(tau=.8, frame1=int(a[ix]), frame2=int(b[ix]), stage='triple',
                                  score_num=num, score_den=den, qx=qx, qy=qy, qz=qz, qw=qw,
                                  tx=tx, ty=ty, tz=tz, translation_den=10**12))
    pose_time = perf_counter()-tick
    with (outdir/'verified_positives.csv').open('w') as f:
        fields = ['tau','frame1','frame2','stage','score_num','score_den','qx','qy','qz','qw',
                  'tx','ty','tz','translation_den']
        writer = csv.DictWriter(f, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(positive_rows,key=lambda r:(int(r['frame2']),int(r['frame1']))))
    with gzip.open(outdir/'remaining_before_cover.csv.gz', 'wt') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('frame1','frame2','attained_float','fractional_upper_num','fractional_upper_den'))
        for ix in np.flatnonzero(labels == 'pending'):
            writer.writerow((a[ix], b[ix], closest[ix], upper_num[ix], upper_den))
    with (outdir/'residual_decisions.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('decision', 'entire_integer_roster', 'from_original_float_open', 'stage_seconds'))
        in_float = np.isin(codes, float_ids, assume_unique=True)
        for decision, seconds in [('fractional',''), ('seven',trim_time), ('six',''),
                                  ('residual_cut',cut_time), ('prior_pose',''), ('new_pose',pose_time),
                                  ('pending','')]:
            members = labels == decision
            writer.writerow((decision, members.sum(), (members & in_float).sum(), seconds))
    print('Pair labels', hashlib.sha256(labels.astype('S14').tobytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('coarse', type=Path)
    ap.add_argument('floating_open', type=Path)
    ap.add_argument('input_witnesses', type=Path)
    ap.add_argument('outdir', type=Path)
    args = ap.parse_args()
    run(args.source, args.coarse, args.floating_open, args.input_witnesses, args.outdir)
