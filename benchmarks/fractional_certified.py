"""Direct original-decimal upper bounds with an integer spacing-gap lookup table."""
import argparse
import csv
import gzip
import hashlib
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_cascade import STAGES,graph_arrays
from benchmarks.fractional_external import EXPECTED
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_pilot import DEST,groups
from benchmarks.fractional_quantized import GRID,UNIT,bound,floor_root,scale_upper
from benchmarks.test_split import SEED,fit,refinement,rna_scale,sites


def maximum_edge_error(step,max_floor,low,high):
    """Uniform absolute loss error of the conservative integer table, in score units."""
    return (Fraction(step+9,low)+Fraction(max_floor*(high-low),low*high)
            +Fraction(1,2*high)+Fraction(1,UNIT))


@njit(cache=True)
def features(grid,edges):
    result=np.empty((len(grid),len(edges)),dtype=np.int32)
    for k in range(len(grid)):
        for h in range(len(edges)):
            a,b=edges[h]
            x=grid[k,a,0]-grid[k,b,0]
            y=grid[k,a,1]-grid[k,b,1]
            z=grid[k,a,2]-grid[k,b,2]
            result[k,h]=floor_root(x*x+y*y+z*z)
    return result


@njit(cache=True)
def table(max_gap,d,step):
    lookup=np.empty(max_gap//step+1,dtype=np.int32)
    for k in range(len(lookup)):
        # The smallest raw floor-length discrepancy in this bin is k*step.
        lookup[k]=bound(max(0,k*step-5),d)
    return lookup


@njit(cache=True)
def fixed_reject(feat,ii,jj,match,lookup,step,length):
    out=np.zeros(len(ii),dtype=np.bool_)
    for k in range(len(ii)):
        for slots in match:
            total=0
            for e in slots:
                gap=abs(feat[ii[k],e]-feat[jj[k],e])
                total+=lookup[gap//step]
                if 5*total>length*UNIT:
                    break
            if 5*total>length*UNIT:
                out[k]=True
                break
    return out


@njit(cache=True)
def forward(feat,ii,jj,off,right,flat,lookup,step):
    L=len(off)-1
    out=np.zeros(len(ii),dtype=np.bool_)
    for h in range(len(ii)):
        i,j=ii[h],jj[h]
        free=np.ones(L,dtype=np.bool_)
        total=0
        for u in range(L):
            if not free[u]:
                continue
            gap=0
            best=-1
            for k in range(off[u],off[u+1]):
                if free[right[k]]:
                    v=abs(feat[i,flat[k]]-feat[j,flat[k]])
                    if v>gap:
                        gap=v
                        best=right[k]
            if best>=0:
                free[best]=False
                total+=lookup[gap//step]
                if 5*total>L*UNIT:
                    out[h]=True
                    break
    return out


@njit(cache=True)
def weights(feat,i,j,off,right,flat,lookup,step):
    L=len(off)-1
    result=np.zeros((L,L),dtype=np.int32)
    for a in range(L):
        for k in range(off[a],off[a+1]):
            g=abs(feat[i,flat[k]]-feat[j,flat[k]])
            result[a,right[k]]=result[right[k],a]=lookup[g//step]
    return result


def classify(coords,grid,seed,protein,policy,step,pose_check=None,precision_candidates=None,progress=None,pairs=None):
    start=perf_counter()
    n,L,_=coords.shape
    if coords.shape!=grid.shape or grid.dtype!=np.int64 or not 2<=L<=200:
        raise ValueError('expected L by 3 validated grids with 2 to 200 sites')
    if np.max(abs(grid))>500*GRID or step<1:
        raise ValueError('outside safe coordinate or lookup range')
    d=max(.5,1.24*np.cbrt(L-15)-1.8) if protein else rna_scale(L)
    high=scale_upper(L,protein,GRID)
    if high>200000:
        raise ValueError('scale outside the verified int64 domain')
    rng=np.random.default_rng(seed)
    pivot=rng.integers(n)
    if pose_check is None:
        poses=fit(coords,coords[pivot:pivot+1],np.ones((1,L,1)))
    else:
        poses=pose_check.prepare(coords,grid,pivot,protein,d)
    match=np.stack([np.sort(rng.permutation(L)[:2*(L//2)].reshape(-1,2),axis=1) for _ in range(8)])
    graphs=None
    if policy=='fixed':
        edges,ids=np.unique(match.reshape(-1,2),axis=0,return_inverse=True)
        ids=ids.reshape(match.shape[:2])
    else:
        edges=full_edges(L)
        left,right=match[:,:,0],match[:,:,1]
        ids=L*left-left*(left+1)//2+right-left-1
        graphs=graph_arrays(L,n,seed)
        if policy=='auction':
            from benchmarks.fractional_auction import adjacency, trial
            neighbors=[adjacency(L,graph) for graph in graphs[1:]]
    feat=features(grid,edges)
    max_floor=int(feat.max())
    lookup=table(max_floor,high,step)
    low=high-int(protein or L>=30)
    err=maximum_edge_error(step,max_floor,low,high)
    cutoff=(Fraction(2,5)-err)*L*UNIT
    band_floor=cutoff.numerator//cutoff.denominator
    i,j=np.triu_indices(n,1) if pairs is None else pairs
    prep=perf_counter()-start
    states=np.zeros(len(i),dtype=np.int8)
    nfit=nupdate=0
    counts=np.zeros(6,dtype=int)
    for first in range(0,len(i),512):
        active=np.arange(first,min(first+512,len(i)))
        passed=sites(poses[i[active]],poses[j[active]],d).mean(axis=1)>=.8
        if pose_check is not None and passed.any():
            cand=active[passed]
            passed[passed]=pose_check.reference(i[cand],j[cand])
        states[active[passed]]=1
        active=active[~passed]
        if len(active):
            rejected=fixed_reject(feat,i[active],j[active],ids,lookup,step,L)
            states[active[rejected]]=-1
            counts[0]+=np.count_nonzero(rejected)
            active=active[~rejected]
        stages=0 if policy=='fixed' else (3 if policy=='greedy' else 5)
        for stage in range(stages):
            if not len(active):
                break
            graph=graphs[stage if stage<3 else stage-2]
            if stage<3:
                rejected=forward(feat,i[active],j[active],*graph,lookup,step)
            else:
                rejected=np.zeros(len(active),dtype=bool)
                for h,p in enumerate(active):
                    w=weights(feat,i[p],j[p],*graph,lookup,step)
                    if policy=='auction':
                        cutoff=2*L*UNIT//5
                        keep_band=stage==4 and precision_candidates is not None
                        # A dual below this stricter cutoff also cannot fall in the precision band.
                        action=trial(w,*neighbors[stage-3],cutoff,band_floor if keep_band else cutoff,
                                     UNIT//256 if stage==3 else UNIT//64)
                        if action:
                            rejected[h]=action==1
                            continue
                    rows,cols=linear_sum_assignment(w,maximize=True)
                    # Integer entries in a feasible permutation give the actual
                    # witness sum, whether or not the optimizer is exact.
                    val=int(w[rows,cols].sum(dtype=np.int64))
                    rejected[h]=5*val>2*L*UNIT
                    if stage==4 and precision_candidates is not None:
                        precision_candidates[p]=not rejected[h] and val>band_floor
            states[active[rejected]]=-1
            counts[stage+1]+=np.count_nonzero(rejected)
            active=active[~rejected]
        if len(active):
            nfit+=len(active)
            if pose_check is None:
                a,b=coords[i[active]],coords[j[active]]
                vals=sites(fit(a,b,np.ones((1,L,1))),b,d)
                low=vals.mean(axis=1)
                update=low<.8
                calls=np.count_nonzero(update)
                if calls:
                    low[update]=refinement(a[update],b[update],d,vals[update])
                hit=low>=.8
            else:
                hit,calls=pose_check.pairwise(i[active],j[active])
            nupdate+=calls
            states[active[hit]]=1
        if progress is not None:
            block = states[first:first+512]
            progress('screen', int((block == 1).sum()), int((block == -1).sum()))
    elapsed=perf_counter()-start
    return states,[elapsed,prep,nfit,nupdate,*counts,lookup.nbytes,feat.nbytes]


def warm():
    rng=np.random.default_rng(9)
    x=rng.normal(size=(5,6,3))
    x[2:]*=100
    q=np.rint(x*GRID).astype(np.int64)
    f=features(q,full_edges(6))
    lookup=table(int(f.max()),3000,8)
    graph=graph_arrays(6,5,9)[2]
    ids=np.array([0,1])
    forward(f,ids,ids+1,*graph,lookup,8)
    fixed_reject(f,ids,ids+1,np.array([[0,5],[1,9]]),lookup,8,6)
    weights(f,0,1,*graph,lookup,8)


def run(source,grids,dest,policies,step,repeats,all_labels=False):
    warm()
    if source.is_dir():
        tag='test42'
        models=groups()
        targets=sorted(models)
        dense={}
        with gzip.open(dest/'bounds.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                dense[r['target'],int(r['i']),int(r['j'])]=r
        def coords(t):
            return np.stack([np.load(source/(r['sha256']+'.npy')) for r in models[t]])
    else:
        tag=source.stem
        targets=[tag]
        def coords(t):
            with np.load(source) as z:
                x=z['coords']
            return x[np.sort(np.random.default_rng(SEED).permutation(len(x))[:1000])]
    final_labels={}
    precision={}
    suffix='_certified_inline' if all_labels else '_certified'
    if all_labels:
        from benchmarks.fractional_inline import PoseChecks,shared_hits,separate_hits
        points=np.zeros((2,4,3),dtype=np.int64)
        dummy=np.array([0])
        shared_hits(points,dummy,dummy,3000)
        separate_hits(points,dummy,dummy,np.array([[0,0,0,32768]]),np.zeros((1,3),dtype=np.int64),3000)
    with (dest/(tag+suffix+'.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['target','policy','lookup_step','repeat','seconds','index_s','kabsch_pairs',
                     'reweighted_pairs','rejected_fixed']+['rejected_'+s for s in STAGES]
                    +['lookup_bytes','feature_bytes','feasible_pose_hits','certified_rejections','open','sha256'])
        for h,t in enumerate(targets):
            x=coords(t)
            with np.load(grids/(t+'.npz')) as archive:
                q=archive['coarse']
                fine=archive['fine'] if all_labels else None
            digest={}
            for rep in range(repeats):
                shift=(h+rep)%len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    near=(np.zeros(len(x)*(len(x)-1)//2,dtype=bool)
                          if all_labels and policy=='cascade' and rep==0 else None)
                    state,stats=classify(x,q,SEED+int(t,36) if tag=='test42' else SEED,t=='T1284',policy,step,
                                         PoseChecks(fine) if all_labels else None,near)
                    if near is not None:
                        precision[t]=near & (state==0)
                    hashed=hashlib.sha256(state.tobytes()).hexdigest()
                    if policy in digest and digest[policy]!=hashed:
                        raise ValueError('repetitions differ')
                    digest[policy]=hashed
                    count=tuple(np.count_nonzero(state==s) for s in (1,-1,0))
                    if tag=='test42':
                        for label,(i,j) in zip(state,zip(*np.triu_indices(len(x),1))):
                            r=dense.get((t,i,j))
                            if (r is not None and float(r['lower'])>=.8)!=(label==1):
                                raise ValueError('accepted set changed')
                            if label==-1 and r is not None and float(r['dense_fractional'])>=.8+1e-12:
                                raise ValueError('integer certificate exceeds float optimum')
                    elif count[0]!=EXPECTED[tag][0]:
                        raise ValueError('accepted count changed')
                    if policy=='cascade':
                        final_labels[t]=state
                    wr.writerow([t,policy,step,rep,*stats,*count,hashed])
                    f.flush()

    if final_labels:
        np.savez_compressed(dest/(tag+suffix+'_labels.npz'),**final_labels)
    if precision:
        np.savez_compressed(dest/(tag+'_precision_band.npz'),**precision)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    p.add_argument('--step',type=int,default=8)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--policies',nargs='+',choices=['fixed','greedy','cascade'],default=['fixed','greedy','cascade'])
    p.add_argument('--all-labels',action='store_true',help='also verify every reported positive in the timed search')
    a=p.parse_args()
    run(a.source,a.grids,a.output,a.policies,a.step,a.repeats,a.all_labels)
