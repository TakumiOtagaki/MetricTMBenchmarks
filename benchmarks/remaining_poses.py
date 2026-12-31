"""Search for attainable scores among the decisions left open by fractional matching."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import lower_bound, scale_interval
from benchmarks.fractional_pilot import groups
from benchmarks.test_split import SEED, rna_scale


def poses(x, y, weights):
    """Fit x onto y once for each row of nonnegative residue weights."""
    weights = weights / weights.sum(axis=1, keepdims=True)
    cx, cy = weights @ x, weights @ y
    cov = np.einsum('kli,klj->kij', weights[:, :, None]*(x-cx[:, None]), y-cy[:, None])
    u, _, vt = np.linalg.svd(cov)
    u[:, :, -1] *= np.where(np.linalg.det(u @ vt) < 0, -1., 1.)[:, None]
    rot = u @ vt
    trans = cy - np.einsum('ki,kij->kj', cx, rot)
    return rot, trans


def explore(x, y, d, rng, n_random, iterations, target=.80001):
    L = len(x)
    starts = [np.ones(L)]
    for length in sorted({min(L, 4), max(3,L//4), max(3,L//2)}):
        for a in np.linspace(0,L-length,8,dtype=int):
            starts.append((np.arange(L)>=a) & (np.arange(L)<a+length))
    for _ in range(n_random):
        w = np.zeros(L)
        w[rng.choice(L,3,replace=False)] = 1.
        starts.append(w)
    weights = np.array(starts)
    best = (-1., None, None, 0, 0)
    for step in range(iterations+1):
        r, t = poses(x, y, weights)
        residual = (x @ r + t[:,None]-y) / d
        site = 1./(1.+np.einsum('kli,kli->kl',residual,residual))
        scores = site.mean(axis=1)
        k = int(scores.argmax())
        if scores[k] > best[0]:
            best = (scores[k], r[k], t[k], k, step)
        if best[0] >= target:
            break
        weights = site**2
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--random',type=int,default=24)
    p.add_argument('--iterations',type=int,default=32)
    args=p.parse_args()
    manifest=groups()
    with gzip.open('results/extended_study/fractional/bounds.csv.gz','rt') as source, args.output.open('x') as dest:
        writer=csv.writer(dest,lineterminator='\n')
        writer.writerow('target i j previous_lower fractional_upper reached_lower start iteration lower_num denominator qx qy qz qw tx ty tz'.split())
        target=None
        for row in csv.DictReader(source):
            upper,lower=float(row['dense_fractional']),float(row['lower'])
            if upper < .8 or lower>=.8:
                continue
            if target!=row['target']:
                target=row['target']
                paths=[args.cache/r['sha256'] for r in manifest[target]]
                models=np.stack([np.load(str(path)+'.npy') for path in paths])
                grids=np.stack([np.load(str(path)+'.grid.npy') for path in paths])
                dest.flush()
            i,j=int(row['i']),int(row['j'])
            L=models.shape[1]
            rng=np.random.default_rng([SEED,int(target,36),i,j])
            val,rot,trans,start,step=explore(models[i],models[j],rna_scale(L),rng,args.random,args.iterations)
            if val>upper+1e-10:
                raise ArithmeticError('inconsistent upper bound')
            numerator,quat,t=lower_bound(grids[i],grids[j],rot,trans,scale_interval(L)[0])
            writer.writerow([target,i,j,lower,upper,val,start,step,numerator,L*10**6,*quat,*t])


if __name__=='__main__':
    main()
