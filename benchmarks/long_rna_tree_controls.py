"""Generate complete five-start scores and two independent pruning bounds."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np
from numba import njit
from scipy.spatial.distance import squareform
from benchmarks.adk_tree_compare import measure
from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_quantized import UNIT as PENALTY, bound
from benchmarks.long_rna_cluster_cuts import ticks, UNIT
from benchmarks.pivot_distance_cascade import upper_distance_squared
from benchmarks.test_split import SEED, rna_scale
from benchmarks.threshold_kabsch import block_features


@njit
def penalties(lengths,ii,jj,dhi):
    scores=np.zeros(len(ii),np.int64)
    for k in range(len(ii)):
        n=lengths.shape[1]
        width=lengths.shape[2]
        for start in range(0,n,width):
            size=min(width,n-start)
            free=np.ones(size,np.bool_)
            for u in range(size):
                if not free[u]:
                    continue
                best=0
                partner=-1
                for v in range(u+1,size):
                    if free[v]:
                        gap=abs(lengths[ii[k],start+u,v]-lengths[jj[k],start+u,v])
                        if gap>best:
                            best=gap
                            partner=v
                if partner!=-1:
                    free[partner]=False
                    scores[k]+=bound(best-5,dhi)
    return scores


def bounds(grid,pivots,dlo,dhi):
    n,length,_=grid.shape
    ii,jj=np.triu_indices(n,1)
    den=PENALTY*length
    feats=block_features(grid,np.random.default_rng(SEED).permutation(length))
    pen=penalties(feats,ii,jj,dhi)
    direct=squareform(np.array([ticks(Fraction(den-int(p),den),False) for p in pen]))
    reverse=np.zeros_like(direct)
    upper=np.full_like(direct,UNIT)
    for p in pivots:
        loss=upper_distance_squared(grid,p,dlo)
        h=np.array([ticks(Fraction(den-int(v),den),True) for v in loss])
        lower=direct[p]
        reverse=np.maximum(reverse,lower[:,None]-h[None,:])
        upper=np.minimum(upper,h[:,None]+h[None,:])
    np.fill_diagonal(upper,0)
    return direct,np.maximum(reverse,reverse.T),upper


def main(cache,out,t):
    with np.load(cache/f'{t}.npz') as f:
        x,g=f['xyz'],f['grid']
    n,L,_=x.shape
    i,j=np.triu_indices(n,1)
    rng=np.random.default_rng(SEED)
    piv=rng.choice(n,4,replace=False)
    penalties(np.zeros((2,2,2),np.int32),np.array([0]),np.array([1]),10000)
    begin=process_time()
    direct,rev,upper=bounds(g,piv,*scale_interval(L))
    bound_time=process_time()-begin
    one,t1=measure(x,i,j,[None],rna_scale(L))
    alt,t4=measure(x,i,j,np.linspace(0,L-L//2,4,dtype=int),rna_scale(L))
    five=np.minimum(one,alt)
    if np.any(np.maximum(direct,rev)/UNIT>five+1e-10):
        raise ValueError('lower distance exceeds fitted distance')
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/f'{t}.npz',one=one[i,j],five=five[i,j],direct=direct[i,j],
                        reverse=rev[i,j],upper=upper[i,j],pivots=piv,t1=t1,t5=t1+t4,tbounds=bound_time)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('out',type=Path);p.add_argument('t')
    main(**vars(p.parse_args()))
