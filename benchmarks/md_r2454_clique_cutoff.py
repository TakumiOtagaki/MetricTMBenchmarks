"""Bracket the TM-score cutoff at which the R2454 sample's four-member clique disappears."""
import argparse
import csv
import ctypes
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_r2454_clique import fixed_size_cliques
from benchmarks.md_r2454_cover import MANIFEST
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor


def run(labels,cache,grid_cache,library,folder):
    with np.load(labels) as z:
        states=z['R2454']
    with MANIFEST.open() as f:
        roster=list(csv.DictReader(f))
    x,y=np.triu_indices(len(roster),1)
    definite=fixed_size_cliques(x,y,states==1,4)
    possible=fixed_size_cliques(x,y,states>=0,4)
    if len(definite)!=1 or possible!=definite or fixed_size_cliques(x,y,states>=0,5):
        raise ValueError('The sample has not yet been shown to have a unique maximum four-clique')
    group=next(iter(definite))
    archive_group={int(roster[k]['archive_identifier']) for k in group}
    with (folder/'quartet_exact_scores.csv').open() as f:
        lower={(int(r['first']),int(r['second'])):Fraction(int(r['floor_numerator']),int(r['denominator']))
               for r in csv.DictReader(f) if r['second']!='mean'}
    if {v for edge in lower for v in edge}!=archive_group or len(lower)!=6:
        raise ValueError('Pose labels do not match the graph')
    edge=min(lower,key=lower.get)
    bottleneck=lower[edge]
    with np.load(grid_cache) as z:
        ids=z['model_id']
        grid=z['grid']
        units=int(z['units'])
    ai,bi=[int(np.flatnonzero(ids==k)[0]) for k in edge]
    with np.load(cache) as z:
        ix={int(v):k for k,v in enumerate(z['model_id'])}
        a,b=[z['coords'][ix[k]] for k in edge]
    weight=np.ones((1,22))
    for _ in range(80):
        rot,trans=poses(a,b,weight)
        sq=np.sum(((a@rot[0]+trans[0]-b)/.6)**2,axis=1)
        weight=(1+sq[None])**(-2)
    w_int=np.ascontiguousarray(np.rint(1024*weight[0]),dtype=np.int64)
    xa,xb=grid[ai],grid[bi]
    floor=min(2**62,weighted_floor(xa,xb,w_int))
    fn=ctypes.CDLL(str(library.resolve())).rigid_reject_weighted_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,
                 ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
    fn.restype=ctypes.c_int
    upper=Fraction(1)
    with (folder/'quartet_cutoff.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('first','second','tau_num','tau_den','rejected','nodes','translation_depth','rotations',
                    'translations','seconds'))
        for tau,cap,depth in [(Fraction('0.81'),50000,12),(Fraction('0.809'),100000,14),
                              (Fraction('0.808'),180000,15),(Fraction('0.8079'),200000,16)]:
            if not bottleneck<tau<upper:
                continue
            stats=np.zeros(4,dtype=np.int64)
            start=perf_counter()
            state=fn(xa,xb,22,3*units//5,cap,depth,stats,tau.numerator,tau.denominator,4,w_int,floor)
            if state not in (0,1):
                raise ArithmeticError('Invalid rigid threshold result')
            w.writerow((*edge,tau.numerator,tau.denominator,state,cap,depth,*stats[:2],perf_counter()-start))
            f.flush()
            if state:
                upper=tau
    triangles=[tuple(z) for z in combinations(sorted(archive_group),3)
               if min(lower[i,j] for i,j in combinations(z,2))>=Fraction('.81')]
    print('Four-clique critical cutoff lies in [',float(bottleneck),float(upper),').')
    print('Triples at .81:',triangles)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('labels','cache','grid_cache','library','folder'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    run(a.labels,a.cache,a.grid_cache,a.library,a.folder)
