"""Reconstruct recorded full-pool poses/covers from source decimals and rational Rodrigues rotations."""
import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.md_r2454_adaptive_edges import SCORE


def turn(x,q):
    # Right multiplication by a rotation uses the negative first cross term.
    q=np.array(q,dtype=object);axis=q[:3];s=q[3]
    den=sum(int(t)**2 for t in q)
    first=np.cross(axis,x)
    return den*x+2*(np.cross(axis,first)-s*first),den


def enclosure(x,unit,q,scale):
    turn_x,den=turn(len(x)*x-x.sum(axis=0),q)
    den*=len(x)*int(unit);num=turn_x*scale
    quo,rem=num//den,num%den
    return np.ascontiguousarray(quo+(2*rem>den)+((2*rem==den)&(quo%2==1)),dtype=np.int64)


def score(x,ux,y,uy,q,t):
    xx,n=turn(x,q);ux,uy=int(ux),int(uy)
    diff=xx*uy*10**8+np.array(t,dtype=object)*(ux*uy*n)-y*(ux*n*10**8)
    f=9*(ux*uy*n*10**8)**2
    return sum(SCORE*f//(f+25*int(s)) for s in (diff*diff).sum(1))


def run(source,library,paths,out):
    start=process_time()
    with np.load(source) as g:ids=g['model_id'];x=g['raw_decimal'].astype(object);unit=g['raw_unit']
    idx={int(v):k for k,v in enumerate(ids)}
    fn=ctypes.CDLL(str(library.resolve())).rigid_reject_weighted_at
    p=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[p,p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,p,
                 ctypes.c_int64,ctypes.c_int64,ctypes.c_int,p,ctypes.c_int64]
    fn.restype=ctypes.c_int
    digest=hashlib.sha256();pos=neg=0
    cases={}
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                if not int(r['certified']):continue
                a,b=int(r['archive_i']),int(r['archive_j'])
                if (a,b) in cases and int(r['certified'])!=int(cases[a,b]['certified']):raise ArithmeticError('Conflict')
                cases[a,b]=r
    for (a,b),r in cases.items():
        i,j=idx[a],idx[b]
        ints=lambda key:tuple(map(int,r[key].split()))
        lower=score(x[i],unit[i],x[j],unit[j],ints('pose_q'),ints('pose_t_1e8'))
        if lower!=int(r['lower_num']) or 22*SCORE!=int(r['lower_den']):raise ArithmeticError('Pose replay differs')
        val=int(r['certified'])
        if val==1:
            if 5*lower<4*22*SCORE:raise ArithmeticError('Pose is below threshold')
            pos+=1
        else:
            if 5*lower>=4*22*SCORE:raise ArithmeticError('Rigid rejection conflicts with its feasible pose')
            scale=int(r['units_per_A'])
            xg=enclosure(x[i],unit[i],ints('cover_qx'),scale);yg=enclosure(x[j],unit[j],ints('cover_qy'),scale)
            w=np.ascontiguousarray(ints('weights'),dtype=np.int64)
            floor=int(r['weighted_sse_floor'])
            if floor>min(2**62,weighted_floor(xg,yg,w)):raise ArithmeticError('Unsupported SSE lower bound')
            stats=np.zeros(4,dtype=np.int64)
            status=fn(xg,yg,22,3*scale//5,int(r['node_limit']),int(r['translation_depth']),
                      stats,4,5,4,w,floor)
            if status!=1 or tuple(stats[:2])!=(int(r['rotations']),int(r['translations'])):
                raise ArithmeticError(f'Rigid proof does not replay for {a},{b}')
            neg+=1
        digest.update(np.array([a,b,val,lower],dtype='<i8').tobytes())
    meta=dict(positive=pos,negative=neg,source_pose_digest=digest.hexdigest(),process_cpu_s=process_time()-start)
    out.write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('library',type=Path);p.add_argument('out',type=Path)
    p.add_argument('paths',type=Path,nargs='+')
    a=p.parse_args();run(a.source,a.library,a.paths,a.out)
