"""Evaluate rotation-conditioned two-site and anchor certificates on source grid coordinates."""
import argparse
import csv
import ctypes
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist,squareform

from benchmarks.md_r2454_full_graph import edge_arrays
from benchmarks.md_r2454_cover import MANIFEST,LABELS
from benchmarks.test_split import SEED
from metrictm import two_point_penalty


class RotationFilter:
    def __init__(self,source,lib):
        with np.load(source) as z:
            self.ids=z['model_id']
            self.coords=np.ascontiguousarray(z['coarse'],dtype=np.int64)
        self.coords-=((self.coords.max(axis=1)+self.coords.min(axis=1))//2)[:,None,:]
        self.length=np.stack([squareform(pdist(x)) for x in self.coords])
        self.index={int(x):i for i,x in enumerate(self.ids)}
        self.fn=ctypes.CDLL(str(lib.resolve())).md_rotation_edges
        p=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        p32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.fn.argtypes=[p,p,p32,ctypes.c_int,ctypes.c_int,ctypes.c_int,p]
        self.fn.restype=ctypes.c_int

    def one(self,a,b,nodes,depth,boxes):
        i,j=self.index[a],self.index[b]
        # Assignment is only a proposal. Every certified inequality follows
        # from the checked permutation and the original-coordinate enclosure.
        weights=two_point_penalty(abs(self.length[i]-self.length[j])/6000)
        rows,perm=linear_sum_assignment(weights,maximize=True)
        if not np.array_equal(rows,np.arange(22)):raise ArithmeticError('Incomplete permutation')
        perm=np.ascontiguousarray(perm,dtype=np.int32)
        stats=np.zeros(5,dtype=np.int64)
        tick=perf_counter()
        val=self.fn(self.coords[i],self.coords[j],perm,nodes,depth,boxes,stats)
        if val not in (0,1):raise ArithmeticError('Input outside the audited domain')
        return val,stats,perf_counter()-tick,perm


def trial(src,lib,output,nodes,depth,boxes,quantity):
    engine=RotationFilter(src,lib)
    with MANIFEST.open() as f:ids=np.array([int(r['archive_identifier']) for r in csv.DictReader(f)])
    path=Path('results/extended_study/fractional/R2454_strong_open.csv.gz')
    with gzip.open(path,'rt') as f:gray=[(int(r['i']),int(r['j'])) for r in csv.DictReader(f)]
    with np.load(LABELS) as z:labels=z['R2454']
    x,y=np.triu_indices(1000,1)
    rng=np.random.default_rng(SEED)
    pairs=[(*gray[k],-1) for k in np.sort(rng.choice(len(gray),quantity,replace=False))]
    pairs+=list(zip(x[labels==1],y[labels==1],np.ones((labels==1).sum(),dtype=int)))
    with output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('archive_i archive_j true_label certified cap rot_depth translation_depth visits deepest packed anchor_binned anchor_boxes kernel_s'.split())
        for a,b,gold in pairs:
            no,s,t,_=engine.one(int(ids[a]),int(ids[b]),nodes,depth,boxes)
            if no and gold==1:raise ArithmeticError('Certified positive excluded')
            w.writerow((ids[a],ids[b],gold,-no,nodes,depth,boxes,*s,t));f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--nodes',type=int,default=2000);p.add_argument('--depth',type=int,default=10)
    p.add_argument('--boxes',type=int,default=1);p.add_argument('--sample',type=int,default=128)
    a=p.parse_args();trial(a.source,a.library,a.output,a.nodes,a.depth,a.boxes,a.sample)
