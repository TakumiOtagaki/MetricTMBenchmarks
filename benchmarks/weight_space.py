"""Benchmark source-integer weighted Kabsch certificates on eight-site GCAA hard pairs."""
import argparse
import csv
import ctypes
import hashlib
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_audit import UNIT
from benchmarks.full_trimmed_audit import block_table
from benchmarks.trimmed_envelope_audit import integer_group_loss
from benchmarks.trimmed_whole_audit import compact_sums
from metrictm import fit

Q=8192
N=8
D=300
I=ctypes.c_int64
P=ctypes.POINTER(I)


def ptr(array):
    return array.ctypes.data_as(P)


def load_fn(path):
    fn=ctypes.CDLL(str(path.resolve())).weight_reject
    fn.argtypes=[P,I,P,P,P,ctypes.c_int,ctypes.c_int,I,P]
    fn.restype=ctypes.c_int
    return fn


def prepare(x,y,flags=3):
    # Recentering each structure separately leaves every optimum unchanged.
    x,y=x-x[0],y-y[0]
    stats=compact_sums(x,y)
    max_int=np.iinfo(np.int64).max
    if 5*Q*Q*max(np.abs(stats.astype(object)).sum(axis=0))>=max_int:
        raise OverflowError('weighted sufficient statistics would exceed int64')
    if D**2*(N*Q**2+5*N*Q**3)>=max_int:
        raise OverflowError('weighted SSE cutoff outside int64')
    stats=np.ascontiguousarray(stats,dtype=np.int64)
    if flags==0:
        empty=np.zeros(256,np.int64)
        return stats,empty,empty,np.zeros(N,np.int64),float("nan")
    sizes,_,low=block_table(stats,list(range(N)))
    bounds=np.zeros(2**N,np.int64)
    for group in range(1,2**N):
        cuts=[0]*(int(sizes[group])+1)
        masks=[]
        sub=group
        while sub:
            masks.append(sub)
            sub=(sub-1)&group
        ids=np.asarray(masks)
        for k in range(1,len(cuts)):
            cuts[k]=int(low[ids[sizes[ids]==k]].min())
        loss=integer_group_loss(cuts,D*D)
        bounds[group]=((len(cuts)-1)*UNIT*Q-loss*Q+UNIT-1)//UNIT
    px,py=x/D,y/D
    pose=fit(px,py)
    for _ in range(20):
        scores=1/(1+np.sum((pose-py)**2,axis=1))
        pose=fit(px,py,scores**2)
    scores=1/(1+np.sum((pose-py)**2,axis=1))
    return stats,low,bounds,np.ascontiguousarray(np.rint(scores*Q),dtype=np.int64),scores.mean()


def search(fn,geometry,ranks,flags,cap):
    stats,low,lim,ref,_=geometry
    counts=np.zeros(6,np.int64)
    rejected=fn(ptr(stats),D,ptr(low),ptr(lim),ptr(ref),ranks,flags,cap,ptr(counts))
    return rejected,*counts.tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/gcaa-packed.npz'))
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-space.so'))
    p.add_argument('--roster',type=Path,default=Path('reports/followup/md/rigid1000000.csv'))
    p.add_argument('--limit',type=int)
    p.add_argument('--cap',type=int,default=100000)
    p.add_argument('--ranks',nargs='+',type=int,choices=[1,2],default=[1])
    p.add_argument('--flags',nargs='+',type=int,choices=range(4),default=[3])
    p.add_argument("--repeats",type=int,default=1)
    args=p.parse_args()
    fn=load_fn(args.lib)
    with np.load(args.grid) as z:
        xyz=z['xyz_milli']
        if hashlib.sha256(xyz.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
            raise ValueError('GCAA XTC coordinate digest mismatch')
    with args.roster.open() as f:
        rows=list(csv.DictReader(f))
    if args.limit:rows=rows[:args.limit]
    with args.out.open('x',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','rep','input_stage','pose_score','global_group_upper','ranks','flags',
                    'node_cap','rejected','visited','interval_prunes','chord_prunes','reference_prunes',
                    'grid_leaves','pending_boxes','prepare_s','search_s','prior_pose_search_s'])
        for rep in range(args.repeats):
          for r in rows:
            i,j=int(r['frame1']),int(r['frame2'])
            tick=perf_counter()
            geometry=prepare(xyz[i],xyz[j],max(args.flags))
            prep=perf_counter()-tick
            for ranks in args.ranks:
                for flags in args.flags:
                    tick=perf_counter()
                    result=search(fn,geometry,ranks,flags,args.cap)
                    w.writerow([i,j,rep,args.roster.stem,geometry[-1] if np.isfinite(geometry[-1]) else '',
                                geometry[2][-1]/(N*Q) if max(args.flags)&1 else '',ranks,flags,
                                args.cap,*result,prep,perf_counter()-tick,r.get('seconds','')])
                    out.flush()


if __name__=='__main__':
    main()
