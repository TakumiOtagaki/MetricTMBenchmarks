"""Apply the integer stationary translation and weighted SSE cover to open rows."""
import argparse
import csv
import ctypes
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from benchmarks.certificate_audit import scale_interval
from benchmarks.long_rna_closure import grid
from benchmarks.rigid_quadratic import weighted_floor


@lru_cache(None)
def kernel(path):
    fn=ctypes.CDLL(str(path.resolve())).rigid_rank_relative
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    integer=ctypes.c_int64
    fn.argtypes=[ptr,ptr,ptr,integer,integer,integer,integer,ctypes.c_int,ptr,integer,integer,ptr,integer]
    fn.restype=ctypes.c_int
    return fn


def key(row):
    return row['target'],int(row['i']),int(row['j'])


def run(task):
    r,args=task
    t,i,j=key(r)
    g=grid(args.cache,t)
    x,y=g[i],g[j]
    L=len(x)
    lo,hi=scale_interval(L)
    a,b,c,w=(int(r[k]) for k in ('qx','qy','qz','qw'))
    n=a*a+b*b+c*c+w*w
    mat=np.array([[n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                  [2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)],
                  [2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)]],dtype=object)
    u=np.array([int(r[k]) for k in ('tx','ty','tz')],dtype=object)
    e=x.astype(object)@mat+n*(u-y)
    d2=(n*lo)**2
    denom=(d2+np.square(e).sum(axis=1))**2
    weights=np.asarray((2*1024*d2**2+denom)//(2*denom),dtype=np.int64)
    start=process_time()
    E=min(2**62,weighted_floor(x,y,weights))
    stats=np.zeros(4,np.int64)
    flag=kernel(args.library)(x,y,np.zeros_like(x),L,lo,hi,args.nodes,args.depth,stats,4,5,weights,E)
    if flag not in (0,1) or stats[2]:
        raise ArithmeticError('invalid stationary cover result')
    digest=hashlib.sha256(weights.astype('<i8',copy=False).tobytes()).hexdigest()
    return [t,i,j,'reject' if flag else 'open',E,digest,stats[0],stats[1],stats[3],f'{process_time()-start:.6f}']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','cache','witnesses','prior','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--skip',type=Path)
    p.add_argument('--rotation',type=Path)
    p.add_argument('--nodes',type=int,default=20000)
    p.add_argument('--depth',type=int,default=12)
    p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args()
    with args.prior.open() as f:
        todo={key(r) for r in csv.DictReader(f) if (r.get('verdict')=='open' or r.get('excluded')=='0')}
    if args.rotation:
        with args.rotation.open() as f:
            todo.difference_update(key(r) for r in csv.DictReader(f) if r['excluded']=='1')
    if args.skip:
        with args.skip.open() as f:
            todo.difference_update(key(r) for r in csv.DictReader(f))
    with args.witnesses.open() as f:
        records=[r for r in csv.DictReader(f) if key(r) in todo]
    if {key(r) for r in records}!=todo or len(records)!=len(todo):
        raise ValueError('missing or duplicate pose')
    tick=perf_counter()
    with args.out.open('w',newline='') as f, ProcessPoolExecutor(args.jobs) as pool:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j verdict weighted_sse_floor weights_sha256 rotation_cells translation_boxes max_depth cpu_s'.split())
        for row in pool.map(run,((r,args) for r in records),chunksize=1):
            w.writerow(row)
            f.flush()
    print(f'{len(records)} pairs, {perf_counter()-tick:.3f} wall seconds')


if __name__=='__main__':
    main()
