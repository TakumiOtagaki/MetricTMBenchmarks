"""Try an equivalent orientation of obstinate pairs in the certified rotation cover."""
import argparse
import csv
import json
import ctypes
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_source_grids import archived_decimals
from benchmarks.md_common_quartet import matrix
from benchmarks.md_r2454_cover import MANIFEST
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor


def exact_grid(x,rotation,units):
    q=tuple(map(int,np.rint(Rotation.from_matrix(rotation).as_quat()*10**10)))
    den,rot=matrix(q)
    centered=x-x.sum(axis=0)/len(x)
    turned=centered@rot/den
    grid=np.array([[round(k*units) for k in p] for p in turned],dtype=np.int64)
    return grid,q


def run(archive,pairs,library,output,nodes,depth,orientation,mode,cutoff,prior,timing=None,id_space='sample'):
    start_total=perf_counter()
    cutoff=Fraction(cutoff)
    excluded=set()
    for path in prior:
        with path.open() as f:
            for r in csv.DictReader(f):
                tau=Fraction(int(r['tau_num']),int(r['tau_den'])) if 'tau_num' in r else Fraction(4,5)
                if int(r['rejected']) and tau<=cutoff:
                    excluded.add((r['i'],r['j']))
    opener=gzip.open if pairs.suffix=='.gz' else open
    with opener(pairs,'rt') as f:
        selected=[r for r in csv.DictReader(f) if (r['i'],r['j']) not in excluded]
    if id_space=='sample':
        with MANIFEST.open() as f:
            ids={r['local_index']:r['archive_identifier'] for r in csv.DictReader(f)}
    else:
        ids={r[k]:r[k] for r in selected for k in ('i','j')}
    for r in selected:
        if r.setdefault('archive_i',ids[r['i']])!=ids[r['i']] or r.setdefault('archive_j',ids[r['j']])!=ids[r['j']]:
            raise ValueError('Roster has an inconsistent archive Model_ID')
    names={r[k] for r in selected for k in ('archive_i','archive_j')}
    start_source=perf_counter()
    source={name:np.array([[Fraction(v) for v in p] for p in dec],dtype=object)
            for name,dec in archived_decimals('R2454',archive,names)}
    read_seconds=perf_counter()-start_source
    if set(source)!=names:
        raise ValueError('Missing model')
    fn=ctypes.CDLL(str(library.resolve())).rigid_reject_weighted_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,
                 ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
    fn.restype=ctypes.c_int
    # Put an approximately good residual pose off the faces of dyadic quaternion cells.
    S=Rotation.from_quat([3,5,7,19]).as_matrix() if orientation=='interior' else np.eye(3)
    prep_seconds=cover_seconds=0.
    rejects=0
    with output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('i','j','archive_i','archive_j','rejected','id_space','orientation','mode','tau_num','tau_den','node_cap','translation_depth',
                    'units_per_A','qx_xyzw','qy_xyzw','rotations','translations','deepest','seconds'))
        for row in selected:
            start_pair=perf_counter()
            x,y=[source[row[k]] for k in ('archive_i','archive_j')]
            xf,yf=x.astype(float),y.astype(float)
            weights=np.ones((1,len(x)))
            for _ in range(64):
                r,t=poses(xf,yf,weights)
                sq=np.sum(((xf@r[0]+t[0]-yf)/.6)**2,axis=1)
                weights=(1+sq[None])**(-2)
            w_int=np.ascontiguousarray(np.rint(1024*weights[0]),dtype=np.int64)
            _,_,axes=np.linalg.svd(yf-yf.mean(axis=0),full_matrices=False)
            basis=axes.T.copy()
            if np.linalg.det(basis)<0:
                basis[:,-1]*=-1
            for units in [400000,300000,200000]:
                a,qa=exact_grid(x,r[0]@basis@S,units)
                b,qb=exact_grid(y,basis,units)
                if max(np.abs(a).max(),np.abs(b).max())<=10**7:
                    break
            else:
                raise ValueError('Model exceeds supported grid range')
            floor=min(2**62,weighted_floor(a,b,w_int))
            stats=np.zeros(4,dtype=np.int64)
            tick=perf_counter()
            prep_seconds+=tick-start_pair
            state=fn(a,b,len(a),3*units//5,nodes,depth,stats,cutoff.numerator,cutoff.denominator,mode,w_int,floor)
            duration=perf_counter()-tick
            cover_seconds+=duration
            rejects+=int(state==1)
            if state not in (0,1):
                raise ArithmeticError('Invalid cover result')
            w.writerow((row['i'],row['j'],row['archive_i'],row['archive_j'],state,id_space,orientation,mode,cutoff.numerator,cutoff.denominator,nodes,depth,
                        units,' '.join(map(str,qa)),' '.join(map(str,qb)),*stats[:2],stats[3],duration))
            f.flush()
    if timing:
        result=dict(pairs=len(selected),models=len(names),certified_negative=rejects,unresolved=len(selected)-rejects,
                    source_read_s=read_seconds,pose_and_integer_bounds_s=prep_seconds,
                    rigid_cover_s=cover_seconds,total_s=perf_counter()-start_total)
        timing.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','pairs','library','output'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--nodes',type=int,default=200000)
    ap.add_argument('--depth',type=int,default=16)
    ap.add_argument('--orientation',choices=['interior','identity'],default='interior')
    ap.add_argument('--tau',default='0.8')
    ap.add_argument('--timing',type=Path)
    ap.add_argument('--id-space',choices=['sample','archive'],default='sample')
    ap.add_argument('--mode',type=int,choices=[3,4],default=4)
    ap.add_argument('--prior',nargs='*',type=Path,default=[])
    a=ap.parse_args()
    run(a.archive,a.pairs,a.library,a.output,a.nodes,a.depth,a.orientation,a.mode,a.tau,a.prior,a.timing,a.id_space)
