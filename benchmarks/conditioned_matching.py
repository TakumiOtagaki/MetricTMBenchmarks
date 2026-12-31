"""Condition a fractional two-site certificate on the best-fitting residue."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist, squareform

from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.residual_layers import _loss, load_decoys
from metrictm import two_point_penalty


def smaller_optimal_residual(gap):
    """Smaller residual in an unconstrained minimizing two-site configuration."""
    u=gap/2
    large=gap>2/np.sqrt(3)
    s=gap[large]
    p=2/(s*s+2+s*np.hypot(s,2))
    u[large]=2*p/(s+np.sqrt(np.maximum(0,s*s-4*p)))
    return u


def make_witness(gaps, all_edges):
    """Optimize fractional weights once; precompute the two-site minimizers."""
    i,j = all_edges.edges.T
    penalties = two_point_penalty(gaps[i,j])
    cert = all_edges.fractional(penalties)
    ia,ib = all_edges.edges[cert.ids].T.copy()
    weights = cert.twice*.5
    gap, w = gaps[ia,ib], penalties[cert.ids]
    u=smaller_optimal_residual(gap)
    slack = np.ones(len(gaps))
    np.add.at(slack,ia,-weights)
    np.add.at(slack,ib,-weights)
    if np.any(slack<0):
        raise ArithmeticError('witness uses more than one unit at a site')
    return ia,ib,weights,gap,w,u,slack


@njit(cache=True)
def _restricted(s, w, u, a, b, qa, qb):
    """Minimum loss for two sites with residuals >=a,b and sum >=s."""
    if a+b >= s:
        return qa+qb
    if (u>=a and s-u>=b) or (s-u>=a and u>=b):
        return w
    return min(qa+_loss(s-a), qb+_loss(s-b))


@njit(cache=True)
def conditioned_loss(gaps, ia, ib, weights, s, w, u, slack, grid, restricted):
    """Minimum certified total loss over all best-site and radius-bin cases."""
    n=len(gaps)
    base=0.
    for k in range(len(w)):
        base+=weights[k]*w[k]
    best=n*_loss(grid[-1])
    radii=np.empty(n)
    losses=np.empty(n)
    a=0.
    for b in grid:
        if n*_loss(a)>=best:
            break
        for h in range(n):
            total=base
            for j in range(n):
                t=max(a,gaps[h,j]-b)
                radii[j]=t
                losses[j]=_loss(t)
                total+=slack[j]*losses[j]
            for k in range(len(w)):
                if total>=best:
                    break
                i,j=ia[k],ib[k]
                if restricted:
                    q=_restricted(s[k],w[k],u[k],radii[i],radii[j],losses[i],losses[j])
                else:
                    q=max(w[k], losses[i]+losses[j])
                total+=weights[k]*max(0.,q-w[k])
            best=min(best,total)
        a=b
    return best


@njit(cache=True)
def cutoff_rejected(gaps, ia, ib, weights, s, w, u, slack, grid, tau):
    """Stop as soon as some best-site/bin case still admits the cutoff."""
    n=len(gaps)
    need=n*(1-tau)
    base=np.dot(weights,w)
    if base>need:
        return True
    if n*_loss(grid[-1])<=need:
        return False
    radii=np.empty(n)
    losses=np.empty(n)
    a=0.
    for b in grid:
        if n*_loss(a)>need:
            break
        for h in range(n):
            start=base
            for j in range(n):
                radii[j]=max(a,gaps[h,j]-b)
                losses[j]=_loss(radii[j])
                start+=slack[j]*losses[j]
            cheap=start
            for k in range(len(w)):
                cheap+=weights[k]*max(0.,losses[ia[k]]+losses[ib[k]]-w[k])
                if cheap>need:
                    break
            if cheap>need:
                continue
            tight=start
            for k in range(len(w)):
                i,j=ia[k],ib[k]
                q=_restricted(s[k],w[k],u[k],radii[i],radii[j],losses[i],losses[j])
                tight+=weights[k]*max(0.,q-w[k])
                if tight>need:
                    break
            if tight<=need:
                return False
        a=b
    return True


def run(cache, source, out, subdivisions):
    """All previously unresolved pairs plus all feasible-positive controls at .8."""
    from collections import defaultdict
    groups=defaultdict(list)
    with gzip.open(source,'rt') as f:
        for r in csv.DictReader(f):
            if float(r['dense_fractional'])>=.8 or float(r['lower'])>=.8:
                groups[r['target']].append(r)
    # Fixed grid, including a tail where the bound exceeds any old fractional
    # loss. Refining it cannot weaken either conditional certificate.
    grid=np.arange(1,2*subdivisions+1,dtype=float)/subdivisions
    toy=np.array([[0.,2.,1.],[2.,0.,3.],[1.,3.,0.]])
    witness=make_witness(toy,EdgeSet(3,full_edges(3)))
    conditioned_loss(toy,*witness,grid,False)
    conditioned_loss(toy,*witness,grid,True)
    cutoff_rejected(toy,*witness,grid,.8)
    with gzip.open(out,'xt',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['target','i','j','length','role','subdivisions','known_lower','fractional_upper',
                         'cheap_upper','restricted_upper','assignment_s','cheap_s','restricted_s','cutoff_cascade_s'])
        for target,coords,d,_ in load_decoys(cache):
            length=coords.shape[1]
            lens=np.stack([pdist(x) for x in coords])
            edges=EdgeSet(length,full_edges(length))
            for row in groups[target]:
                i,j=int(row['i']),int(row['j'])
                g=squareform(abs(lens[i]-lens[j])/d)
                start=perf_counter()
                witness=make_witness(g,edges)
                fractional=1-np.dot(witness[2],witness[4])/length
                after_assignment=perf_counter()
                cheap=1-conditioned_loss(g,*witness,grid,False)/length
                after_cheap=perf_counter()
                # Cheap rejection already resolves the classification. The
                # restricted bound is still measured to compare bound values.
                tight=1-conditioned_loss(g,*witness,grid,True)/length
                end=perf_counter()
                reject=cutoff_rejected(g,*witness,grid,.8)
                cascade_end=perf_counter()
                lo=float(row['lower'])
                if (abs(fractional-float(row['dense_fractional']))>2e-10 or cheap>fractional+2e-12
                        or tight>cheap+2e-12 or lo>tight+2e-10 or reject!=(tight<.8)):
                    raise ArithmeticError((target,i,j,lo,tight,cheap,fractional))
                writer.writerow([target,i,j,length,'positive' if lo>=.8 else 'open',subdivisions,
                                 lo,fractional,cheap,tight,after_assignment-start,
                                 after_cheap-after_assignment,end-after_cheap,cascade_end-end])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--prior',type=Path,default=Path('results/extended_study/fractional/bounds.csv.gz'))
    p.add_argument('--subdivisions',type=int,default=8)
    args=p.parse_args()
    if args.subdivisions<1:
        p.error('positive grid subdivisions required')
    run(args.decoys,args.prior,args.out,args.subdivisions)


if __name__=='__main__':
    main()
