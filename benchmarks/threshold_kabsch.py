"""Compare per-pair early acceptance with and without a greedy two-site upper bound.

The timed input contains original floating coordinates and their conservative
decimal-derived grid. Preparation and first-time compilation are outside the timer.
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.threshold_pivot_fits import refine_reference
from benchmarks.test_split import SEED, fit, rna_scale, sites


def prepare(data, extracted, output):
    from benchmarks.long_rna_replay import source_grid
    with Path('results/long-rna-pools/models.csv').open() as stream:
        roster = list(csv.DictReader(stream))
    for target in sorted({row['target'] for row in roster}):
        grid, xyz = source_grid(data, extracted, target, roster)
        np.savez(output / (target + '.npz'), grid=grid, xyz=xyz)


def early_fit(x, y, d, tau):
    z = fit(x, y, np.ones((1, x.shape[1], 1)))
    values = sites(z, y, d)
    best = values.mean(axis=1)
    active = np.flatnonzero(best < tau)
    values = values[active]
    updates = 0
    for _ in range(10):
        if not len(active):
            break
        updates += len(active)
        z = fit(x[active], y[active], values[:, :, None]**2)
        values = sites(z, y[active], d)
        score = values.mean(axis=1)
        keep = (score < tau) & (score > best[active] + 1e-10)
        best[active] = np.maximum(best[active], score)
        active, values = active[keep], values[keep]
    return best, updates


def block_features(grid, order):
    n, length, _ = grid.shape
    width = 24
    lengths = np.zeros((n, length, width), dtype=np.int32)
    for start in range(0, length, width):
        block = order[start:start + width]
        points = grid[:, block]
        delta = points[:, :, None] - points[:, None, :]
        if np.max(np.abs(delta)) >= 10**8:
            raise OverflowError('coordinate norm budget exceeded')
        squares = (delta * delta).sum(axis=-1)
        roots = np.sqrt(squares).astype(np.int64)
        if np.any(roots**2 > squares) or np.any((roots+1)**2 <= squares):
            raise ArithmeticError('invalid floor square root')
        lengths[:, start:start+len(block), :len(block)] = roots
    return lengths


def compile_exclusion():
    from numba import njit
    from benchmarks.fractional_quantized import bound

    @njit
    def exclude(lengths, a, b, dhi, max_shortfall):
        result = np.zeros(len(a), dtype=np.bool_)
        _, length, width = lengths.shape
        for k in range(len(a)):
            # Each selected edge consumes its two endpoints within this block.
            # Subtract five grid units for rounding as in the fixed-matching replay.
            loss = 0
            for start in range(0, length, width):
                size = min(width, length-start)
                free = np.ones(size, dtype=np.bool_)
                for u in range(size):
                    if not free[u]:
                        continue
                    gap = 0
                    partner = -1
                    for v in range(u+1, size):
                        if free[v]:
                            diff = abs(lengths[a[k], start+u, v] - lengths[b[k], start+u, v])
                            if diff > gap:
                                partner, gap = v, diff
                    if partner != -1:
                        free[partner] = False
                        loss += bound(gap-5, dhi)
                if loss > max_shortfall:
                    result[k] = True
                    break
        return result

    exclude(np.zeros((2,2,2),np.int32),np.array([0]),np.array([1]),10000,0)
    return exclude


def timed_run(xyz, grid, tau, screen, exclude, refine_pivot=False, pair_fits=True):
    from benchmarks.fractional_quantized import UNIT, scale_upper
    start = process_time()
    n,length,_ = xyz.shape
    ii,jj = np.triu_indices(n,1)
    d = rna_scale(length)
    accepted = np.zeros(len(ii), dtype=bool)
    rejected = np.zeros(len(ii), dtype=bool)
    if screen:
        rng = np.random.default_rng(SEED)
        pivot = rng.integers(n)
        posed = fit(xyz,xyz[pivot:pivot+1],np.ones((1,length,1)))
        if refine_pivot:
            second, _ = refine_reference(xyz,xyz[pivot:pivot+1],d,posed)
        lengths = block_features(grid,np.random.default_rng(SEED).permutation(length))
        dhi = scale_upper(length,False,10000)
        limit = UNIT*length*(tau.denominator-tau.numerator)//tau.denominator
    updates = fits = 0
    for k in range(0,len(ii),64):
        ids = np.arange(k,min(k+64,len(ii)))
        a,b = ii[ids],jj[ids]
        if screen:
            accepted[ids] = sites(posed[a],posed[b],d).mean(axis=1) >= float(tau)
            if refine_pivot:
                accepted[ids] |= sites(second[a],second[b],d).mean(axis=1) >= float(tau)
            ids = ids[~accepted[ids]]
            rejected[ids] = exclude(lengths,ii[ids],jj[ids],dhi,limit)
            ids = ids[~rejected[ids]]
        if pair_fits and len(ids):
            scores, count = early_fit(xyz[ii[ids]],xyz[jj[ids]],d,float(tau))
            accepted[ids] = scores >= float(tau)
            updates += count
            fits += len(ids)
    return accepted, rejected, fits, updates, process_time()-start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    for arg in ('data','extracted','cache'):
        prep.add_argument(arg,type=Path)
    bench = sub.add_parser('run')
    bench.add_argument('cache',type=Path)
    bench.add_argument('out',type=Path)
    bench.add_argument('--refine-pivot',action='store_true',help='also use reweighted reference placements for early acceptance')
    bench.add_argument('--repeats',type=int,default=2)
    bench.add_argument('--tau',type=Fraction,nargs='+',default=list(map(Fraction,['0.6','0.7','0.8'])))
    args = p.parse_args()
    if args.action == 'prepare':
        args.cache.mkdir(exist_ok=True)
        prepare(args.data,args.extracted,args.cache)
        return
    if args.repeats < 1 or any(not 0 <= t <= 1 for t in args.tau):
        p.error('need repeats >= 1 and tau in [0,1]')
    exclude = compile_exclusion()
    with args.out.open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target tau rep method pairs accepted rejected open fit_pairs weight_updates cpu_s'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            with np.load(args.cache/(target+'.npz')) as source:
                xyz,grid = source['xyz'],source['grid']
            for tau in args.tau:
                for rep in range(args.repeats):
                    runs = {}
                    for screen in ((False,True) if rep%2==0 else (True,False)):
                        hit,neg,fits,updates,timing = timed_run(xyz,grid,tau,screen,exclude,args.refine_pivot)
                        runs[screen] = hit
                        w.writerow([target,str(tau),rep+1,('screen_refined_pivot' if args.refine_pivot else 'screen') if screen else 'all',len(hit),
                                    hit.sum(),neg.sum(),(~(hit|neg)).sum(),fits,updates,timing])
                    if np.any(runs[False] & ~runs[True]):
                        raise ArithmeticError('screen lost an attained positive')
                    f.flush()


if __name__ == '__main__':
    main()
