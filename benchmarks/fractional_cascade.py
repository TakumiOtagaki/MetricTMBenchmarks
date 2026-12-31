"""Apply cheap feasible matchings before exact fractional assignments in full batches."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from benchmarks.fractional_matching import sparse_edges
from benchmarks.fractional_pilot import DEST, groups
from benchmarks.fractional_external import EXPECTED
from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites

STAGES = ['forward2','forward8','forward_dense','assignment_sparse','assignment_dense']
POLICIES = ('original','two','greedy','dense_only','cascade','quickfit_then_cascade','refine_then_cascade')


@njit(cache=True)
def weight(gap,d):
    s=gap/d
    if s<=2/np.sqrt(3):
        return 2*s*s/(4+s*s)
    q=1/s
    return (3-np.sqrt(1+4*q*q))/2


def graph_arrays(L,n,seed):
    rng=np.random.default_rng(seed)
    rng.integers(n)
    first_two=np.concatenate([rng.permutation(L)[:2*(L//2)].reshape(-1,2) for _ in range(2)])
    first_two=np.unique(np.sort(first_two,axis=1),axis=0)
    all_e=np.stack(np.triu_indices(L,1),axis=1)
    graphs=[]
    for edges in (first_two,sparse_edges(L,n,seed),all_e):
        u,v=edges.T
        # Compact pdist index (row-major order on all i<j).
        flat=L*u-u*(u+1)//2+v-u-1
        offsets=np.r_[0,np.cumsum(np.bincount(u,minlength=L))]
        graphs.append((offsets,v.copy(),flat))
    return graphs


@njit(cache=True)
def forward_reject(features,ii,jj,off,v,flat,d,limit):
    """Take each still-free site and its most discrepant free higher-index neighbor."""
    L=len(off)-1
    mask=np.zeros(len(ii),dtype=np.bool_)
    for h in range(len(ii)):
        i,j=ii[h],jj[h]
        free=np.ones(L,dtype=np.bool_)
        total=0.
        for u in range(L):
            if not free[u]:
                continue
            best=0.
            neighbor=-1
            for k in range(off[u],off[u+1]):
                if free[v[k]]:
                    dx=abs(features[i,flat[k]]-features[j,flat[k]])
                    if dx>best:
                        best=dx
                        neighbor=v[k]
            if neighbor>=0:
                free[neighbor]=False
                total+=weight(best,d)
                if total>limit:
                    mask[h]=True
                    break
    return mask


@njit(cache=True)
def matrix(features,i,j,off,v,flat,d):
    L=len(off)-1
    w=np.zeros((L,L))
    for u in range(L):
        for k in range(off[u],off[u+1]):
            value=weight(abs(features[i,flat[k]]-features[j,flat[k]]),d)
            w[u,v[k]]=w[v[k],u]=value
    return w


def strong(state,ids,i,j,feat,graphs,d,L,policy,rejects,tests):
    todo={'two':[0],'greedy':[0,1,2],'dense_only':[4]}.get(policy,range(5))
    # Tiny numerical threshold margin is conservative. The independent audit
    # reconstructs weights from selected edges on the original decimals.
    limit=L*(.2+1e-12)
    for stage in todo:
        if not len(ids):
            break
        tests[stage]+=len(ids)
        which=min(stage,2) if stage<3 else stage-2
        off,v,flat=graphs[which]
        if stage<3:
            mask=forward_reject(feat,i[ids],j[ids],off,v,flat,d,limit)
        else:
            mask=np.zeros(len(ids),dtype=bool)
            for z,q in enumerate(ids):
                w=matrix(feat,i[q],j[q],off,v,flat,d)
                row,col=linear_sum_assignment(w,maximize=True)
                mask[z]=w[row,col].sum()>2*limit
        state[ids[mask]]=-1
        rejects[stage]+=sum(mask)
        ids=ids[~mask]
    return ids


def classify(coords,d,seed,policy):
    start=perf_counter()
    n,L,_=coords.shape
    poses,old_features=index(coords,seed)
    if policy!='original':
        graphs=graph_arrays(L,n,seed)
        internal=np.stack([pdist(x) for x in coords])
    i,j=np.triu_indices(n,1)
    states=np.zeros(len(i),dtype=np.int8)
    tests=np.zeros(5,dtype=np.int64)
    rejects=tests.copy()
    direct=updates=0
    prep=perf_counter()-start
    for first in range(0,len(i),512):
        ids=np.arange(first,min(first+512,len(i)))
        lower=sites(poses[i[ids]],poses[j[ids]],d).mean(axis=1)
        states[ids[lower>=.8]]=1
        ids=ids[lower<.8]
        if len(ids):
            ub=matching(old_features,i[ids],j[ids],d,L)
            states[ids[ub<.8]]=-1
            ids=ids[ub>=.8]
        early=policy not in ('original','quickfit_then_cascade','refine_then_cascade')
        if early and len(ids):
            ids=strong(states,ids,i,j,internal,graphs,d,L,policy,rejects,tests)
        direct+=len(ids)
        if len(ids):
            a,b=coords[i[ids]],coords[j[ids]]
            vals=sites(fit(a,b,np.ones((1,L,1))),b,d)
            hit=vals.mean(axis=1)>=.8
            states[ids[hit]]=1
            ids,vals=ids[~hit],vals[~hit]
            if policy=='quickfit_then_cascade' and len(ids):
                kept=strong(states,ids,i,j,internal,graphs,d,L,policy,rejects,tests)
                vals=vals[np.searchsorted(ids,kept)]
                ids=kept
            updates+=len(ids)
            if len(ids):
                hit=refinement(coords[i[ids]],coords[j[ids]],d,vals)>=.8
                states[ids[hit]]=1
                if policy=='refine_then_cascade':
                    strong(states,ids[~hit],i,j,internal,graphs,d,L,policy,rejects,tests)
    elapsed=perf_counter()-start
    return states,[elapsed,prep,direct,updates,*tests,*rejects]


def warm():
    x=np.stack([np.arange(9.).reshape(3,3)]*2)
    f=np.stack([pdist(a) for a in x])
    g=graph_arrays(3,2,SEED)[0]
    forward_reject(f,np.array([0]),np.array([1]),*g,1.,.6)
    linear_sum_assignment(matrix(f,0,1,*g,1.),maximize=True)


def run(path,dest,policies,repeats):
    warm()
    if path.is_dir():
        tag='test42'
        models=groups()
        pairs={}
        with gzip.open(dest/'bounds.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                pairs[(r['target'],int(r['i']),int(r['j']))]=r
        def load(target):
            x=np.stack([np.load(path/(r['sha256']+'.npy')) for r in models[target]])
            return x,rna_scale(x.shape[1]),SEED+int(target,36)
        targets=sorted(models)
    else:
        tag=path.stem
        with np.load(path) as z:
            raw=z['coords']
            chosen=np.sort(np.random.default_rng(SEED).permutation(len(raw))[:1000])
            x=raw[chosen]
        def load(target):
            L=x.shape[1]
            return x,rna_scale(L) if tag=='R2454' else max(.5,1.24*np.cbrt(L-15)-1.8),SEED
        targets=[tag]
    with (dest/(tag+'_cascade.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['target','policy','repeat','seconds','index_s','kabsch_pairs','reweighted_pairs']
                    +['tested_'+k for k in STAGES]+['rejected_'+k for k in STAGES]
                    +['accepted','rejected','open','sha256'])
        for t,target in enumerate(targets):
            coords,d,seed=load(target)
            full_hash=None
            for rep in range(repeats):
                shift=(t+rep)%len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    state,measurement=classify(coords,d,seed,policy)
                    count=tuple(np.count_nonzero(state==s) for s in (1,-1,0))
                    digest=hashlib.sha256(state.tobytes()).hexdigest()
                    complete=policy not in ('original','two','greedy')
                    if complete:
                        if full_hash is not None and digest!=full_hash:
                            raise ValueError('changed full policy decision')
                        full_hash=digest
                    if tag=='test42':
                        truth=np.full(len(state),-1,dtype=np.int8)
                        for idx,(i,j) in enumerate(zip(*np.triu_indices(len(coords),1))):
                            r=pairs.get((target,i,j))
                            if r is not None:
                                truth[idx]=1 if float(r['lower'])>=.8 else (-1 if complete and float(r['dense_fractional'])<.8 else 0)
                        if complete or policy=='original':
                            np.testing.assert_array_equal(truth,state)
                        elif not np.array_equal(truth==1,state==1):
                            raise ValueError('lost known positive')
                    elif count[0]!=EXPECTED[tag][0] or (policy=='original' and count!=EXPECTED[tag]):
                        raise ValueError('external baseline contradiction')
                    wr.writerow([target,policy,rep,*measurement,*count,digest])
                    f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    a=p.parse_args()
    run(a.path,a.output,a.policies,a.repeats)
