"""Bound all fixed-C-alpha AdK pairs at several cutoffs on the same input frames."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.certificate_audit import lower_bound
from benchmarks.fractional_certified import table, features
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_quantized import GRID, UNIT, scale_upper
from benchmarks.remaining_poses import poses
from benchmarks.rigid_pilot import load_cutoff



def load(source):
    with np.load(source) as z:
        raw = z['coords']
        if raw.shape != (98,214,3) or raw.dtype != np.float32:
            raise ValueError('expected the 98 deposited AdK-DIMS C-alpha frames')
        if not np.array_equal(z['resids'], np.arange(1,215)):
            raise ValueError('different residue roster')
    x = raw.astype(np.float64)
    # Each input is dyadic float32. Multiplication by GRID fits the
    # float64 significand exactly on this coordinate range.
    if not np.isfinite(x).all() or np.abs(x).max()>500:
        raise ValueError('coordinate range')
    return x, np.rint(x*GRID).astype(np.int64)


def interval_table(grid, L):
    edges = full_edges(L)
    f = features(grid, edges)
    dhi = scale_upper(L, True, GRID)
    lookup = table(int(f.max()), dhi, 8)
    return edges, f, lookup, dhi


def pair_lower(x,y,gx,gy,d,dlo):
    # Full-chain and two domain-independent half-chain starts, with a shared
    # proper rigid motion for all sites in each refinement.
    L=len(x)
    weights=np.array([np.ones(L),np.arange(L)<L//2,np.arange(L)>=L//2])
    best=-1.
    for _ in range(21):
        rot,trans=poses(x,y,weights)
        residual=(x@rot + trans[:,None]-y)/d
        site=1/(1+np.einsum('kli,kli->kl',residual,residual))
        scores=site.mean(axis=1)
        k=int(scores.argmax())
        if scores[k]>best:
            best=scores[k]
            pose=rot[k],trans[k]
        weights=site*site
    return lower_bound(gx,gy,*pose,dlo)


def screen(source,dest):
    x,grid=load(source)
    n,L=x.shape[:2]
    edges,feat,lookup,dhi=interval_table(grid,L)
    d=1.24*np.cbrt(L-15)-1.8
    W=np.zeros((L,L),np.int64)
    with gzip.open(dest,'xt') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('i j lower_num lower_den upper_num upper_den rmsd qx qy qz qw tx ty tz'.split())
        for j in range(1,n):
            for i in range(j):
                lo,quat,shift=pair_lower(x[i],x[j],grid[i],grid[j],d,dhi-1)
                w=lookup[np.abs(feat[i]-feat[j])//8]
                W[edges[:,0],edges[:,1]]=W[edges[:,1],edges[:,0]]=w
                a,b=linear_sum_assignment(W, maximize=True)
                shortfall=int(W[a,b].sum(dtype=np.int64))
                den=2*L*UNIT
                u,t=poses(x[i],x[j],np.ones((1,L)))
                rmsd=np.sqrt(np.square(x[i]@u[0]+t[0]-x[j]).sum(axis=1).mean())
                writer.writerow([i,j,lo,L*10**6,den-shortfall,den,rmsd,*quat,*shift])
            out.flush()


def cover(source,screen_path,lib,dest,tau,nodes,depth,mode,prior_paths):
    x,grid=load(source)
    L=x.shape[1];dhi=scale_upper(L,True,GRID)
    fn=load_cutoff(lib)
    previous=set()
    for path in prior_paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                if int(row['tau_percent'])!=tau:
                    raise ValueError('different cutoff')
                if int(row['rejected']):
                    previous.add((int(row['i']),int(row['j'])))
    with gzip.open(screen_path,'rt') as f, dest.open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('i j tau_percent rejected rotations translations seconds'.split())
        for row in csv.DictReader(f):
            i,j=int(row['i']),int(row['j'])
            if 100*int(row['lower_num'])>=tau*int(row['lower_den']):continue
            if 100*int(row['upper_num'])<tau*int(row['upper_den']) or (i,j) in previous:continue
            start=perf_counter();stats=np.zeros(4,np.int64)
            val=fn(grid[i],grid[j],L,dhi,nodes,depth,stats,tau,100,mode)
            if val<0:raise ValueError('outside integer domain')
            writer.writerow([i,j,tau,val,*stats[:2],perf_counter()-start])
            out.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('screen')
    for name in ('source','dest'): s.add_argument(name,type=Path)
    s=sub.add_parser('cover')
    for name in ('source','screen','lib','dest'): s.add_argument(name,type=Path)
    s.add_argument('--tau',type=int,choices=(80,90,95),required=True)
    s.add_argument('--nodes',type=int,default=2000)
    s.add_argument('--depth',type=int,default=10)
    s.add_argument('--mode',type=int,choices=(0,1,2,3),default=2)
    s.add_argument('--prior',nargs='*',type=Path,default=[])
    a=p.parse_args()
    if a.action=='screen':screen(a.source,a.dest)
    else:cover(a.source,a.screen,a.lib,a.dest,a.tau,a.nodes,a.depth,a.mode,a.prior)
