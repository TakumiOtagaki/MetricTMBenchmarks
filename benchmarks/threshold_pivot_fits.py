"""Reuse one reweighted pose per model in every comparison to its pool mates."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.test_split import SEED, fit, rna_scale, sites


def refine_reference(xyz, ref, d, ordinary):
    best_pose = ordinary.copy()
    z = ordinary
    values = sites(z,ref,d)
    best = values.mean(axis=1)
    for _ in range(10):
        z = fit(xyz,ref,values[:,:,None]**2)
        values = sites(z,ref,d)
        score = values.mean(axis=1)
        take = score > best
        best_pose[take] = z[take]
        best = np.maximum(best,score)
    return best_pose, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with args.output.open('w') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow('target tau pivot pairs ordinary_accept reweighted_accept both_accept union_accept triangle_accept triangle_only'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            with np.load(args.cache/(target+'.npz')) as pool:
                xyz = pool['xyz']
            n,length,_ = xyz.shape
            d = rna_scale(length)
            pivot = np.random.default_rng(SEED).integers(n)
            ref = xyz[pivot:pivot+1]
            ordinary = fit(xyz,ref,np.ones((1,length,1)))
            best_pose, best = refine_reference(xyz, ref, d, ordinary)
            i,j = np.triu_indices(n,1)
            first,second = np.empty(len(i)),np.empty(len(i))
            for k in range(0,len(i),64):
                a,b = i[k:k+64],j[k:k+64]
                first[k:k+64] = sites(ordinary[a],ordinary[b],d).mean(axis=1)
                second[k:k+64] = sites(best_pose[a],best_pose[b],d).mean(axis=1)
            triangle = 1-(np.sqrt(np.maximum(0,1-best[i]))+np.sqrt(np.maximum(0,1-best[j])))**2
            if np.any(triangle > second+1e-10):
                raise ArithmeticError('relative pose violates its triangle bound')
            for tau in (.6,.7,.8):
                a,b,t = first>=tau, second>=tau, triangle>=tau
                w.writerow([target,tau,pivot,len(i),sum(a),sum(b),sum(a&b),sum(a|b),sum(t),sum(t&~(a|b))])


if __name__=='__main__':
    main()
