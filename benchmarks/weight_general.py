"""C ABI wrappers and score-box timing on GCAA and R2454 source rosters."""
import argparse
import csv
import ctypes
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np


def load_weight(path):
    fn=ctypes.CDLL(str(path.resolve())).weight_general
    grid=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[grid,grid,ctypes.c_int,ctypes.c_int64,ctypes.c_int,ctypes.c_int64,grid]
    fn.restype=ctypes.c_int
    return fn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('grid',type=Path)
    p.add_argument('roster',type=Path)
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-general.so'))
    p.add_argument('--pose-control',type=Path)
    p.add_argument('--cap',type=int,default=30000)
    p.add_argument('--limit',type=int)
    p.add_argument('--seed',type=int,default=20261207)
    args=p.parse_args()
    tick=perf_counter()
    fn=load_weight(args.lib)
    with np.load(args.grid) as z:
        if 'xyz_milli' in z:
            x=z['xyz_milli']
            if hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
                raise ValueError('GCAA lattice digest mismatch')
            # Both native routines receive the *same* rounded-coordinate inputs.
            # The documented rigid solver allows half a tick of coordinate error.
            x=np.ascontiguousarray(10*x); d=3000; ids=None
        else:
            if str(z['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
                raise ValueError('R2454 source archive mismatch')
            x=z['grid'];d=3*int(z['units'])//5;ids=z['model_id']
    load_s=perf_counter()-tick
    pose_fun=None
    if args.pose_control:
        from benchmarks.rigid_pilot import load_cutoff
        pose_fun=load_cutoff(args.pose_control)
    with args.roster.open() as handle:
        rows=list(csv.DictReader(handle))
    if args.limit and len(rows)>args.limit:
        ix=np.sort(np.random.default_rng(args.seed).choice(len(rows),args.limit,replace=False))
        rows=[rows[i] for i in ix]
    n=x.shape[1]
    with args.out.open('x',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','n','method','source_load_s','node_cap','rejected','visited','contract',
                    'chord','grid_leaves','pending','prep_s','search_s'])
        for row in rows:
            i,j=tuple(map(int, (row['frame1'],row['frame2']) if 'frame1' in row else (row['i'],row['j'])))
            if ids is not None and (ids[i]!=int(row['archive_i']) or ids[j]!=int(row['archive_j'])):
                raise ValueError('R2454 source identity mismatch')
            for mode in (['score','pose'] if pose_fun is not None else ['score']):
                tick=perf_counter()
                u,v=np.ascontiguousarray(x[i]),np.ascontiguousarray(x[j])
                stats=np.zeros(6,np.int64)
                ready=perf_counter()
                if mode=='score':
                    state=fn(u,v,n,d,1,args.cap,stats)
                else:
                    state=pose_fun(u,v,n,d,1000000,15,stats[:4],4,5,1)
                elapsed=perf_counter()-ready
                if state not in (0,1):
                    raise ArithmeticError('outside native input range')
                w.writerow([i,j,n,mode,load_s,args.cap if mode=='score' else 1000000,state,
                            stats[0],stats[1],stats[2],stats[4],stats[5],ready-tick,elapsed])
            out.flush()


if __name__=='__main__':
    main()
