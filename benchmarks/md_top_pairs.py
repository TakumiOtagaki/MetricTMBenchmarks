"""Bracket T* on the 13 certified GCAA hits using feasible poses and rigid covers."""
import argparse
import csv
import ctypes
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_boundary_audit import rational_witness
from benchmarks.md_exact_residual import DYADIC
from benchmarks.md_residual_poses import MASKS
from benchmarks.remaining_poses import poses


def best_pose(x,y):
    weights = MASKS
    previous = np.full(len(weights), -np.inf)
    best = -1.
    for _ in range(101):
        r,t = poses(x,y,weights)
        delta = (x@r+t[:,None]-y)/.3
        site = 1./(1.+np.sum(delta*delta,axis=2))
        scores = site.mean(axis=1)
        k = int(np.argmax(scores))
        if scores[k] > best:
            best,rot,trans = float(scores[k]),r[k].copy(),t[k].copy()
        active = scores > previous+1e-14
        if not np.any(active):
            break
        previous,weights = scores[active],site[active]**2
    return rational_witness(x,y,rot,trans)


def box_test(library):
    dll=ctypes.CDLL(str(library.resolve()))
    fn=dll.rigid_reject_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,
                 ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn


def grid_for_cover(coords):
    raw=np.rint(coords*DYADIC).astype(np.int64)
    np.testing.assert_array_equal(raw.astype(float)/DYADIC, coords)
    scaled=raw.astype(object)*10000
    grid=(scaled+DYADIC//2)//DYADIC
    if np.any(2*np.abs(grid*DYADIC-scaled)>DYADIC):
        raise ArithmeticError('Incorrect coordinate rounding')
    return np.ascontiguousarray(grid,dtype=np.int64)


def run(source, hits, library, outdir):
    with np.load(source) as z:
        coords=z['coords'].astype(float)
    with hits.open() as f:
        pairs=[(int(r['frame1']),int(r['frame2'])) for r in csv.DictReader(f)]
    fn=box_test(library)
    sites=sorted({i for p in pairs for i in p})
    grids=dict(zip(sites,grid_for_cover(coords[sites])))
    vals={p:best_pose(coords[p[0]],coords[p[1]]) for p in pairs}
    denominator=100000
    best_lower=max(num*denominator//den for num,den,q,t in vals.values())
    cover_path=outdir/'score_bracket_attempts.csv'
    with cover_path.open('w') as logs,(outdir/'score_brackets.csv').open('w') as out:
        lw=csv.writer(logs,lineterminator='\n')
        lw.writerow(('frame1','frame2','cutoff_num','cutoff_den','rejected','node_cap','depth',
                     'rotations','translations','seconds'))
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('frame1','frame2','lower_num','lower_den','upper_num','upper_den',
                    'qx','qy','qz','qw','tx','ty','tz','translation_den'))
        for a,b in sorted(pairs,key=lambda p:-vals[p][0]):
            num,den,q,t=vals[a,b]
            up=95000
            base=(num*denominator+den-1)//den
            # Each tested threshold is above the attainable witness. Only a
            # completed cover can lower the upper endpoint.
            trials=[(base+500,200000,14),(base+200,300000,16)]
            if base<best_lower:
                trials.append((best_lower,400000,16))
            trials.append((base+100,600000,17))
            for target,cap,depth in trials:
                if target>=up or target*den<=num*denominator:
                    continue
                stats=np.zeros(4,dtype=np.int64)
                start=perf_counter()
                status=fn(grids[a],grids[b],8,3000,cap,depth,stats,target,denominator,1)
                if status not in (0,1):
                    raise ArithmeticError('Invalid threshold')
                lw.writerow((a,b,target,denominator,status,cap,depth,*stats[:2],perf_counter()-start))
                logs.flush()
                if status==1:
                    up=target
            w.writerow((a,b,num,den,up,denominator,*q,*t,10**12))
            out.flush()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('source','hits','library','outdir'):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    run(args.source,args.hits,args.library,args.outdir)
