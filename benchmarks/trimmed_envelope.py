"""Pack local geometric loss certificates built from all trimmed-subset SSEs."""
import argparse
import csv
import gzip
import warnings
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist, squareform

from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.residual_layers import load_decoys
from metrictm import two_point_penalty


@lru_cache(maxsize=None)
def subset_masks(m):
    sets=[s for k in range(2,m+1) for s in combinations(range(m),k)]
    a=np.zeros((len(sets),m))
    for r,s in enumerate(sets):
        a[r,list(s)]=1.
    k=a.sum(axis=1).astype(int)
    return a,k


def point_statistics(x,y):
    x=x-x.mean(axis=0)
    y=y-y.mean(axis=0)
    xy=(x[:,:,None]*y[:,None,:]).reshape(len(x),9)
    sq=np.sum(x*x+y*y,axis=1,keepdims=True)
    return np.concatenate([x,y,sq,xy],axis=1)


def subset_sse(stat,size):
    """Vectorized Procrustes SSEs from subset sums, using proper and O(3) rotations."""
    size=np.broadcast_to(size,(len(stat),))
    sx,sy=stat[:,:3],stat[:,3:6]
    energy=stat[:,6]-(sx*sx+sy*sy).sum(axis=1)/size
    cov=stat[:,7:].reshape(-1,3,3)-sx[:,:,None]*sy[:,None,:]/size[:,None,None]
    sv=np.linalg.svd(cov,compute_uv=False)
    uncon=energy-2*sv.sum(axis=1)
    # The integer audit independently verifies the inferred cutoff on source coordinates.
    margin=5e-12*(1+np.abs(energy))
    improper=np.maximum(0.,uncon-margin)
    proper=np.maximum(0.,uncon+4*np.where(np.linalg.det(cov)<0,sv[:,-1],0.)-margin)
    return proper,improper


def trimmed_curve(x,y):
    """E_k for the proper rotation and, separately, the orthogonal control."""
    m=len(x)
    masks,size=subset_masks(m)
    proper,improper=subset_sse(masks@point_statistics(x,y),size)
    minima=np.full((2,m+1),np.inf)
    minima[:,:2]=0.
    for row,res in zip(minima,(proper,improper)):
        np.minimum.at(row,size,res)
    return minima


def envelope_loss(energy):
    """Integrate the lower envelope of E_k+(m-k)t through its hull slopes."""
    hull=[]
    for k,v in enumerate(energy):
        while len(hull)>=2:
            i,j=hull[-2:]
            if (energy[j]-energy[i])*(k-j)<=(v-energy[j])*(j-i):
                break
            hull.pop()
        hull.append(k)
    total=0.
    for i,j in zip(hull,hull[1:]):
        delta=max(0.,energy[j]-energy[i])
        step=j-i
        total+=step*delta/(step+delta)
    return total


@lru_cache(maxsize=None)
def _trim_indices(m):
    return [(d,np.arange(d+1,m+1)) for d in range(m)]


def trim_only(energy):
    """Invert the single-omission-count necessary SSE inequality."""
    m=len(energy)-1
    return max(np.min(k*energy[m-d]/(energy[m-d]+k-d)) for d,k in _trim_indices(m))


def components(n,edges):
    parent=list(range(n))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in edges:
        parent[find(i)]=find(j)
    groups={}
    for i in range(n):
        groups.setdefault(find(i),[]).append(i)
    return list(groups.values())


def proposed_groups(n,selected,maximum,partitions,seed):
    rng=np.random.default_rng(seed)
    comp=components(n,selected)
    groups=set()
    for rep in range(partitions):
        # Alternate between site partitions independent of the pair and
        # partitions of the optimum fractional witness's connected components.
        parts=comp if rep%2==0 else [[i] for i in range(n)]
        pool=[]
        for j in rng.permutation(len(parts)):
            part=parts[j]
            if len(part)>maximum:
                continue
            if len(pool)+len(part)>maximum:
                if len(pool)>=3:
                    groups.add(tuple(sorted(pool)))
                pool=[]
            pool.extend(part)
        if len(pool)>=3:
            groups.add(tuple(sorted(pool)))
    return sorted(groups)


def incidence(n,groups):
    sites=[];cols=[]
    for j,g in enumerate(groups):
        sites.extend(g)
        cols.extend([j]*len(g))
    return coo_matrix((np.ones(len(sites)),(sites,cols)),shape=(n,len(groups))).tocsc()


def packing(gain,inc,return_weights=False):
    # A feasible primal packing supplies a lower bound, even if the LP stopped
    # below its optimum. Repair any tiny numerical degree excess by scaling.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        res=linprog(-gain,A_ub=inc,b_ub=np.ones(inc.shape[0]),bounds=(0,None),
                    method='highs',options={'threads':1})
    if not res.success:
        raise ArithmeticError(res.message)
    w=np.maximum(0.,res.x)
    degree=np.asarray(inc@w)
    w/=max(1.,degree.max())*(1+2e-12)
    return w if return_weights else float(w@gain)


def local_bounds(x,y,d,maximum,partitions,seed,return_witness=False,combined_only=False,sparse=False):
    tick=perf_counter()
    n=len(x)
    edges=EdgeSet(n,full_edges(n))
    base=two_point_penalty(abs(pdist(x)-pdist(y))/d)
    witness=edges.fractional(base)
    original=witness.shortfall(base)
    groups=proposed_groups(n,edges.edges[witness.ids],maximum,partitions,seed)
    prep=perf_counter()-tick
    tick=perf_counter()
    vals=[]
    for group in groups:
        ids=list(group)
        proper,orth=trimmed_curve(x[ids]/d,y[ids]/d)
        vals.append([trim_only(proper),envelope_loss(proper),envelope_loss(orth)])
    geom=perf_counter()-tick
    tick=perf_counter()
    retained=witness.ids if sparse else np.arange(len(base))
    edge_ids=list(map(tuple,edges.edges[retained]))
    base=base[retained]
    inc=incidence(n,edge_ids+groups)
    vals=np.asarray(vals).reshape(-1,3)
    extended=[vals[:,0],vals[:,1],vals[:,2],np.maximum(vals[:,0],vals[:,1])]
    if return_witness:
        v=packing(np.r_[base,extended[-1]],inc,True)
        return edge_ids+groups,v
    if combined_only:
        upper=1-max(original,packing(np.r_[base,extended[-1]],inc))/n
        return upper,len(groups),[prep,geom,perf_counter()-tick]
    scores=[1-max(original,packing(np.r_[base,q],inc))/n for q in extended]
    return [1-original/n,*scores],len(groups),[prep,geom,perf_counter()-tick]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--prior',type=Path,default=Path('results/extended_study/conditioned8.csv.gz'))
    p.add_argument('--size',type=int,default=6)
    p.add_argument('--partitions',type=int,default=4)
    p.add_argument('--controls',action='store_true')
    p.add_argument('--combined-only',action='store_true')
    p.add_argument('--sparse',action='store_true',help='retain only the original active fractional edges')
    p.add_argument('--remaining-from',type=Path,nargs='*',default=[])
    p.add_argument('--threshold',type=float,default=.8)
    args=p.parse_args()
    already=set()
    for path in args.remaining_from:
        with gzip.open(path,'rt') as f:
            for row in csv.DictReader(f):
                if float(row['both'])<args.threshold:
                    already.add((row['target'],int(row['i']),int(row['j'])))
    selected={}
    with gzip.open(args.prior,'rt') as f:
        for row in csv.DictReader(f):
            key=(row['target'],int(row['i']),int(row['j']))
            if (row['role']=='open' or args.controls) and key not in already:
                selected.setdefault(row['target'],[]).append(row)
    with gzip.open(args.out,'xt',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['target','i','j','length','role','size','partitions','groups','lower','fractional',
                    'trim','envelope','orthogonal_envelope','both','prep_s','geometry_s','packing_s','sparse'])
        for target,coords,d,seed in load_decoys(args.decoys):
            for row in selected.get(target,()):
                i,j=int(row['i']),int(row['j'])
                result,g,times=local_bounds(coords[i],coords[j],d,args.size,args.partitions,
                                            seed+1009*i+j,combined_only=args.combined_only,sparse=args.sparse)
                if args.combined_only:
                    if result+1e-10<float(row['known_lower']):
                        raise ArithmeticError((target,i,j,result))
                    w.writerow([target,i,j,len(coords[i]),row['role'],args.size,args.partitions,g,
                                row['known_lower'],row['fractional_upper'],'','','',result,*times,int(args.sparse)])
                    continue
                scores=result
                lo=float(row['known_lower'])
                if (min(scores)+1e-10<lo or abs(scores[0]-float(row['fractional_upper']))>1e-10
                    or scores[2]>scores[3]+1e-8):
                    raise ArithmeticError((target,i,j,lo,scores))
                w.writerow([target,i,j,len(coords[i]),row['role'],args.size,args.partitions,g,lo,
                            *scores,*times,int(args.sparse)])
            f.flush()


if __name__=='__main__':
    main()
