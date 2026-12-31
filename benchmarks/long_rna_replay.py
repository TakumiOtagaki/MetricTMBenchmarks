"""Replay long-RNA decisions using a decimal-derived grid and integer certificate bounds."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import gzip
from math import isqrt
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.certificate_audit import B, lower_bound, scale_interval, transform
from benchmarks.cif_trace import read_trace
from benchmarks.test_split import SEED, fit, rna_scale, sites


def loss_ticks(s, d):
    if 3*s*s <= 4*d*d:
        return B*2*s*s//(4*d*d+s*s)
    p = s*s+2*d*d+s*isqrt(s*s+4*d*d)
    return B*(p-4*d*d)//(p-2*d*d)


def replay(target, grid, xyz, ledger, tau=Fraction(4, 5)):
    start = process_time()
    n, length, _ = grid.shape
    rng = np.random.default_rng(SEED)
    pivot = rng.integers(n)
    matches = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2) for _ in range(8)])
    vec = grid[:, matches[:,:,0]] - grid[:, matches[:,:,1]]
    if np.max(np.abs(vec)) >= 10**8:
        raise OverflowError('coordinate difference exceeds integer norm budget')
    d2 = (vec*vec).sum(axis=-1)
    radii = np.sqrt(d2).astype(np.int64)
    if np.any(radii*radii > d2) or np.any((radii+1)**2 <= d2):
        raise ArithmeticError('floor square root failed')
    dlo, dhi = scale_interval(length)
    # Floor the length difference to 0.01 A bins after allowing for four
    # rounded endpoints and floor square roots, in units of 0.0001 A.
    lookup = np.array([loss_ticks(100*k, dhi) for k in range(int(radii.max())//100+1)])
    scale = rna_scale(length)
    one = np.ones((1,length,1))
    poses = fit(xyz, xyz[pivot:pivot+1], one)
    rt = [transform(x,z) for x,z in zip(xyz, poses)]
    ii, jj = np.triu_indices(n,1)
    den = B*length
    cutoff = (tau.numerator * den + tau.denominator - 1) // tau.denominator
    accept = reject = 0
    for k in range(0, len(ii), 64):
        a, b = ii[k:k+64], jj[k:k+64]
        bins = np.maximum(0, np.abs(radii[a]-radii[b])-5)//100
        total = lookup[bins].sum(axis=-1)
        which = total.argmax(axis=1)
        ub = den-total.max(axis=1)
        remaining = np.flatnonzero(ub >= cutoff)
        reject += len(a)-len(remaining)
        for t in np.flatnonzero(ub < cutoff):
            ledger.writerow([target,a[t],b[t],'upper',ub[t],den,which[t]])
        if not len(remaining):
            continue
        aa, bb = a[remaining], b[remaining]
        x,y = xyz[aa], xyz[bb]
        z = fit(x, y, one)
        common = sites(poses[aa],poses[bb],scale).mean(axis=1)
        values = sites(z,y,scale)
        best = values.mean(axis=1)
        chosen = z.copy()
        for _ in range(10):
            z = fit(x,y,values[:,:,None]**2)
            values = sites(z,y,scale)
            scores = values.mean(axis=1)
            better = scores > best
            best = np.maximum(best,scores)
            chosen[better] = z[better]
        for t in np.flatnonzero(np.maximum(common,best) >= float(tau)):
            i,j = aa[t],bb[t]
            if common[t] > best[t]:
                r1,t1 = rt[i]
                r2,t2 = rt[j]
                r,tr = r1@r2.T,(t1-t2)@r2.T
            else:
                r,tr = transform(x[t],chosen[t])
            num,q,shift = lower_bound(grid[i],grid[j],r,tr,dlo)
            if num >= cutoff:
                accept += 1
                ledger.writerow([target,i,j,'lower',num,den,'',*q,*shift])
    return n, len(ii), accept, reject, len(ii)-accept-reject, process_time()-start


def source_grid(data, extracted, target, models):
    seq = ''.join((data/'RNA3D_decoys/level1/fasta'/(target+'.fasta')).read_text().splitlines()[1:])
    grid,xyz = [],[]
    for row in models:
        if row['target'] != target or int(row['trace_id']) < len(grid):
            continue
        assert int(row['trace_id']) == len(grid)
        _, decimals, coords = read_trace((extracted/row['member']).read_bytes(),seq)
        grid.append([[int((Decimal(v)*10000).to_integral_value()) for v in pt] for pt in decimals])
        xyz.append(coords)
    return np.array(grid), np.stack(xyz)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','extracted','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    with (args.out/'models.csv').open() as f:
        models = list(csv.DictReader(f))
    with gzip.open(args.out/'certificates.csv.gz','wt') as log, (args.out/'replay.csv').open('w') as f:
        ledger = csv.writer(log,lineterminator='\n')
        summary = csv.writer(f,lineterminator='\n')
        ledger.writerow('target i j kind numerator denominator matching qx qy qz qw tx ty tz'.split())
        summary.writerow('target distinct pairs accept reject open replay_cpu_s'.split())
        for target in sorted({r['target'] for r in models}):
            grid, xyz = source_grid(args.data, args.extracted, target, models)
            summary.writerow([target,*replay(target,np.array(grid),np.stack(xyz),ledger)])
            f.flush()


if __name__ == '__main__':
    main()
