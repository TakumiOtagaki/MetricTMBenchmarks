"""Replay achieved poses on the decimal-derived grids for the threshold-fit audit."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import B, lower_bound, scale_interval, transform
from benchmarks.test_split import SEED, fit, rna_scale, sites
from benchmarks.threshold_pivot_fits import refine_reference


def replay(target, grid, xyz, ledger):
    n,length,_ = xyz.shape
    scale = rna_scale(length)
    dlo = scale_interval(length)[0]
    ones = np.ones((1,length,1))
    ref = xyz[np.random.default_rng(SEED).integers(n)][None]
    ordinary = fit(xyz,ref,ones)
    refined,_ = refine_reference(xyz,ref,scale,ordinary)
    pivot_rt = [[transform(x,z) for x,z in zip(xyz,posed)] for posed in (ordinary,refined)]
    ii,jj = np.triu_indices(n,1)
    for k in range(0,len(ii),64):
        a,b = ii[k:k+64],jj[k:k+64]
        x,y = xyz[a],xyz[b]
        poses,score = refine_reference(x,y,scale,fit(x,y,ones))
        scores = np.vstack([sites(z[a],z[b],scale).mean(axis=1) for z in (ordinary,refined)] + [score])
        methods = scores.argmax(axis=0)
        for t in np.flatnonzero(scores.max(axis=0)>=0.6):
            i,j = a[t],b[t]
            method = methods[t]
            if method == 2:
                rot,trans = transform(x[t],poses[t])
            else:
                r1,t1 = pivot_rt[method][i]
                r2,t2 = pivot_rt[method][j]
                rot,trans = r1@r2.T,(t1-t2)@r2.T
            num,q,shift = lower_bound(grid[i],grid[j],rot,trans,dlo)
            ledger.writerow([target,i,j,('common','reweighted_common','pair')[method],
                             scores[method,t],num,B*length,*q,*shift])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    with gzip.open(args.output,'wt') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j source float_score lower_num lower_den qx qy qz qw tx ty tz'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            with np.load(args.cache/(target+'.npz')) as pool:
                replay(target,pool['grid'],pool['xyz'],w)


if __name__=='__main__':
    main()
