"""Test fractional matching on disjoint 24-site blocks for unresolved long RNA pairs."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.certificate_audit import B, scale_interval
from benchmarks.long_rna_pools import load_pool
from benchmarks.long_rna_replay import loss_ticks, source_grid
from benchmarks.test_split import SEED


def run(grid, target, pairs, ledger, full=False, tau=Fraction(4, 5)):
    start = process_time()
    # The two-site shortfall is < 1 and the total edge weight is at most L/2.
    if tau <= Fraction(1, 2) or len(pairs) == 0:
        return len(pairs), 0, len(pairs), process_time()-start
    n, L, _ = grid.shape
    order = np.random.default_rng(SEED).permutation(L)
    blocks = [order] if full else [order[k:k+24] for k in range(0,L,24)]
    lengths = []
    for block in blocks:
        r = np.empty((n,len(block),len(block)),dtype=np.int32)
        for model in range(n):
            pts = grid[model,block]
            vec = pts[:,None]-pts[None,:]
            if np.max(np.abs(vec))>=10**8:
                raise OverflowError('coordinate difference exceeds norm budget')
            sq = (vec*vec).sum(axis=-1)
            roots = np.sqrt(sq).astype(np.int64)
            if np.any(roots*roots>sq) or np.any((roots+1)**2<=sq):
                raise ArithmeticError('invalid floor square root')
            r[model] = roots
        lengths.append(r)
    dhi = scale_interval(L)[1]
    weights = np.array([loss_ticks(100*k,dhi) for k in range(max(int(r.max()) for r in lengths)//100+1)])
    rejected = 0
    den = 2*B*L
    max_loss = den * (tau.denominator - tau.numerator) // tau.denominator
    for i,j in pairs:
        total = 0
        for block,r in zip(blocks,lengths):
            w = weights[np.maximum(0,np.abs(r[i]-r[j])-5)//100]
            rows,cols = linear_sum_assignment(w,maximize=True)
            if len(rows)!=len(block) or len(set(cols))!=len(block):
                raise ArithmeticError('invalid assignment')
            total += int(w[rows,cols].sum())
            if total > max_loss:
                rejected += 1
                ledger.writerow([target,i,j,den-total,den])
                break
    return len(pairs), rejected, len(pairs)-rejected, process_time()-start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','extracted','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--full',action='store_true')
    args = p.parse_args()
    tag = 'assignment-full' if args.full else 'assignment'
    with gzip.open(args.out/'certificates.csv.gz','rt') as f:
        known = {(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f)}
    if args.full:
        with gzip.open(args.out/'assignment-bounds.csv.gz','rt') as f:
            known.update((r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f))
    with (args.out/(tag+'.csv')).open('w') as f, gzip.open(args.out/(tag+'-bounds.csv.gz'),'wt') as g:
        summary = csv.writer(f,lineterminator='\n')
        ledger = csv.writer(g,lineterminator='\n')
        summary.writerow('target entered rejected remaining cpu_s'.split())
        ledger.writerow('target i j upper_num upper_den'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            xyz,manifest = load_pool(args.data,args.extracted,target)
            models = [dict(target=t,trace_id=n,member=m) for t,n,m,*_ in manifest]
            grid,_ = source_grid(args.data,args.extracted,target,models)
            pairs = [(i,j) for i in range(len(xyz)) for j in range(i+1,len(xyz)) if (target,i,j) not in known]
            summary.writerow([target,*run(grid,target,pairs,ledger,args.full)])
            f.flush()


if __name__ == '__main__':
    main()
