"""Threshold certificates with one or two ranked residual anchors."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist,squareform

from benchmarks.conditioned_matching import _restricted, make_witness, smaller_optimal_residual
from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.residual_layers import _loss, load_decoys
from metrictm import two_point_penalty


def full_witness_arrays(gaps):
    return two_point_penalty(gaps),smaller_optimal_residual(gaps)


@njit(cache=True)
def fixed_case(ells,ia,ib,weights,s,w,u,slack,need):
    n=len(ells)
    e=np.empty(n)
    total=0.
    for j in range(n):
        e[j]=_loss(ells[j])
        total+=slack[j]*e[j]
    for k in range(len(w)):
        a,b=ia[k],ib[k]
        total+=weights[k]*_restricted(s[k],w[k],u[k],ells[a],ells[b],e[a],e[b])
        if total>need:
            return True
    return total>need


@njit(cache=True)
def assignment_case(ells,gaps,w,u):
    n=len(ells)
    e=np.empty(n)
    m=np.zeros((n,n))
    for j in range(n):
        e[j]=_loss(ells[j])
    for j in range(n):
        for k in range(j+1,n):
            bound=_restricted(gaps[j,k],w[j,k],u[j,k],ells[j],ells[k],e[j],e[k])
            m[k,j]=m[j,k]=max(0.,bound-e[j]-e[k])
    return m,e.sum()


def ranked_reject(gaps,witness,all_arrays,grid,tau,depth,adapts,max_cases,max_assignments):
    """Return strict rejection, examined cases, assignment calls and budget exhaustion."""
    n=len(gaps)
    need=n*(1-tau)
    seen=assignments=0
    # Out-of-grid tail for even the second-smallest residual at the chosen depth.
    if (n-depth+1)*_loss(grid[-1])<=need:
        raise ValueError('extend the grid to cover the residual tail')
    def resolved(ells,rank):
        nonlocal seen,assignments
        seen+=1
        if seen>max_cases:
            raise StopIteration
        if fixed_case(ells,*witness,need):
            return True
        if rank not in adapts:
            return False
        if assignments==max_assignments:
            raise StopIteration
        assignments+=1
        costs,site_sum=assignment_case(ells,gaps,*all_arrays)
        rows,cols=linear_sum_assignment(costs,maximize=True)
        return site_sum+costs[rows,cols].sum()/2>need

    try:
        left=np.r_[0.,grid[:-1]]
        for a,b in zip(left,grid):
            if n*_loss(a)>need:
                break
            for h in range(n):
                base=np.maximum(a,gaps[h]-b)
                if resolved(base,1):
                    continue
                if depth==1:
                    return False,seen,assignments,False
                for c,d in zip(left,grid):
                    if d<a:
                        continue
                    # All except h have residual >=max(c,a).
                    c=max(c,a)
                    if (n-1)*_loss(c)+_loss(a)>need:
                        break
                    b1=min(b,d)
                    base2=np.maximum(c,gaps[h]-b1)
                    for p in range(n):
                        if p==h or gaps[h,p]>b1+d:
                            continue
                        # p is a site with second-smallest residual. All sites
                        # except h are >=c. h itself must retain its own lower bound.
                        ells=np.maximum(base2,gaps[p]-d)
                        ells[h]=max(a,gaps[h,p]-d)
                        if not resolved(ells,2):
                            return False,seen,assignments,False
        return True,seen,assignments,False
    except StopIteration:
        return False,seen,assignments,True


def run(args):
    groups={}
    with gzip.open(args.prior,'rt') as f:
        for r in csv.DictReader(f):
            if r['role']=='open' or args.controls:
                groups.setdefault(r['target'],[]).append(r)
    grid=np.arange(1,2*args.subdivisions+1,dtype=float)/args.subdivisions
    toy=np.array([[0.,2.,1.],[2.,0.,3.],[1.,3.,0.]])
    toy_w=make_witness(toy,EdgeSet(3,full_edges(3)))
    fixed_case(np.zeros(3),*toy_w,1.)
    assignment_case(np.zeros(3),toy,*full_witness_arrays(toy))
    with gzip.open(args.out,'xt',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['target','i','j','role','subdivisions','method','rejected','cases',
                     'assignments','budget_exhausted','seconds','prep_s'])
        for target,coords,d,_ in load_decoys(args.decoys):
            n=coords.shape[1]
            g_lengths=np.stack([pdist(x) for x in coords])
            edges=EdgeSet(n,full_edges(n))
            for row in groups.get(target,()):
                i,j=int(row['i']),int(row['j'])
                gaps=squareform(abs(g_lengths[i]-g_lengths[j])/d)
                start=perf_counter()
                witness=make_witness(gaps,edges)
                full=full_witness_arrays(gaps)
                prep=perf_counter()-start
                for method in args.methods:
                    depth=2 if method.endswith('2') else 1
                    adapts=() if method.startswith('fixed') else (1,) if method.startswith('top') else (1,2)
                    tick=perf_counter()
                    decision,seen,calls,exhausted=ranked_reject(
                        gaps,witness,full,grid,.8,depth,adapts,args.max_cases,args.max_assignments)
                    elapsed=perf_counter()-tick
                    if decision and row['role']=='positive':
                        raise ArithmeticError((target,i,j))
                    wr.writerow([target,i,j,row['role'],args.subdivisions,method,int(decision),
                                 seen,calls,int(exhausted),elapsed,prep])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--prior',type=Path,default=Path('results/extended_study/conditioned8.csv.gz'))
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--subdivisions',type=int,default=8)
    p.add_argument('--max-cases',type=int,default=25000)
    p.add_argument('--max-assignments',type=int,default=1024)
    p.add_argument('--methods',choices=['fixed1','fixed2','top1','top2','adaptive2'],nargs='+',
                   default=['top1','fixed2','top2','adaptive2'])
    p.add_argument('--controls',action='store_true')
    args=p.parse_args()
    if min(args.subdivisions,args.max_cases,args.max_assignments)<1:
        p.error('positive grid and budgets required')
    run(args)


if __name__=='__main__':
    main()
