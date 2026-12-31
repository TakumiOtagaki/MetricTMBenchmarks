"""Float64 diagnostic for pivot signatures of a fixed collection of residue groups."""
import argparse
import csv
from bisect import bisect_left
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.pivot_index import PivotBlocks
from benchmarks.online_index import upper
from metrictm import matching_features
from benchmarks.test_split import SEED, rna_scale
from benchmarks.trimmed_envelope import envelope_loss


def signature(coords, pivot):
    """Evaluate sqrt(C_G) by all subset sizes on batches of one group."""
    n,m=coords.shape[:2]
    curves=np.full((n,m+1),np.inf)
    curves[:,:2]=0
    for k in range(2,m+1):
        for subset in combinations(range(m),k):
            ids=list(subset)
            if k==2:
                a,b=ids
                gap=np.linalg.norm(coords[:,a]-coords[:,b],axis=1)-np.linalg.norm(pivot[a]-pivot[b])
                sq=.5*gap*gap
            else:
                x=coords[:,ids]-coords[:,ids].mean(axis=1,keepdims=True)
                y=pivot[ids]-pivot[ids].mean(axis=0)
                cov=x.swapaxes(1,2)@y
                sing=np.linalg.svd(cov,compute_uv=False)
                sq=(x*x).sum(axis=(1,2))+(y*y).sum()-2*sing.sum(axis=1)
                sq+=4*np.where(np.linalg.det(cov)<0,sing[:,-1],0.)
            curves[:,k]=np.minimum(curves[:,k],np.maximum(0,sq))
    return np.sqrt(np.array([envelope_loss(row) for row in curves]))


class GroupBlocks(PivotBlocks):
    """Keep identical routing/members as the established segment-length box."""
    def __init__(self,features,group_values,length,d,tau):
        super().__init__(features,length,d,tau,pivots=4,mode="box")
        self.sig=group_values
        shape=(len(self.lo),*group_values.shape[1:])
        self.sig_low=np.empty(shape)
        self.sig_high=np.empty(shape)

    def _rebuild(self,group,members):
        super()._rebuild(group,members)
        values=self.sig[members]
        self.sig_low[group]=values.min(axis=0)
        self.sig_high[group]=values.max(axis=0)

    def _insert_group(self,i):
        # The inherited insertion updates segment extrema incrementally.
        # The block count is small; refresh signature extrema after routing.
        super()._insert_group(i)
        slot=min(bisect_left(self.ends,self._key(i)),len(self.ends)-1)
        group=self.order[slot]
        np.minimum(self.sig_low[group],self.sig[i],out=self.sig_low[group])
        np.maximum(self.sig_high[group],self.sig[i],out=self.sig_high[group])


def bulk_comparison(coords,tau,signatures):
    n,length=coords.shape[:2]
    rng=np.random.default_rng(SEED)
    edges=np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1,2) for _ in range(8)])
    # Coordinates here are already in d units.
    features=np.stack([matching_features(x,edges) for x in coords])
    values=np.stack(signatures,axis=1) # models, partitions, pivots, groups
    tree=GroupBlocks(features,values,length,1.,tau)
    counts=np.zeros(3,dtype=int)
    for i in range(n):
        if i>=4:
            m=len(tree.members)
            size=np.array([len(ids) for ids in tree.members])
            gap=np.maximum(0,np.maximum(tree.lo[:m]-features[i],features[i]-tree.hi[:m]))
            length_reject=upper(gap,1.,length)<tau
            gap=np.maximum(0,np.maximum(tree.sig_low[:m]-values[i],values[i]-tree.sig_high[:m]))
            bound=(gap.max(axis=2)**2).sum(axis=2).max(axis=1)/length
            group_reject=bound>(np.sqrt(1-tau)+1e-7)**2
            counts+=np.array([size[mask].sum() for mask in (group_reject,length_reject,group_reject|length_reject)])
        tree.insert(i)
    return counts


def evaluate(path,group_size,partitions):
    with np.load(path) as z:
        coords=z['coords']
    ids=np.random.default_rng(SEED).permutation(len(coords))[:1000]
    x=coords[ids].astype(float)/rna_scale(coords.shape[1])
    n,L=x.shape[:2]
    rng=np.random.default_rng(71)
    tick=perf_counter()
    partition_signatures=[]
    for p in range(partitions):
        order=rng.permutation(L)
        groups=[order[k:k+group_size] for k in range(0,L,group_size) if L-k>=2]
        ss=np.empty((n,4,len(groups)))
        for g,group in enumerate(groups):
            for h in range(4):
                ss[:,h,g]=signature(x[:,group],x[h,group])
        partition_signatures.append(ss)
    setup_s=perf_counter()-tick
    global_signatures=np.sqrt(np.max([np.square(v).sum(axis=-1) for v in partition_signatures],axis=0)/L)
    counts={}
    for tau in (.8,.95):
        radius=np.sqrt(1-tau)
        total=np.zeros((2,2),dtype=int)
        for i in range(4,n):
            global_gap=abs(global_signatures[:i]-global_signatures[i]).max(axis=1)
            component_sq=np.zeros(i)
            for ss in partition_signatures:
                component_sq=np.maximum(component_sq,(abs(ss[:i]-ss[i]).max(axis=1)**2).sum(axis=1)/L)
            if np.any(global_gap>np.sqrt(component_sq)+1e-7):
                raise AssertionError('component pivots weaker than joint pivot')
            for k,gap in enumerate((global_gap,np.sqrt(component_sq))):
                hits=gap>radius+1e-7
                total[k]=total[k]+[hits[:4].sum(),hits[4:].sum()]
        counts[tau]=(total,bulk_comparison(x,tau,partition_signatures))
    return setup_s,counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--size',type=int,default=4)
    p.add_argument('--partitions',type=int,default=2)
    a=p.parse_args()
    if a.size<2 or a.partitions<1:
        p.error("need groups of at least two sites and at least one partition")
    with a.out.open('w') as f:
        w=csv.writer(f)
        w.writerow('target group_size partitions tau comparison pivot_pairs nonpivot_pairs signature_s group_block_pairs length_block_pairs combined_block_pairs'.split())
        for source in a.inputs:
            seconds,counts=evaluate(source,a.size,a.partitions)
            for tau,(t,bulk) in counts.items():
                for name,pair_counts in zip(('global','per_group'),t):
                    w.writerow([source.stem,a.size,a.partitions,tau,name,*pair_counts,seconds,
                                *(bulk if name=="per_group" else ("","",""))])
            f.flush()
