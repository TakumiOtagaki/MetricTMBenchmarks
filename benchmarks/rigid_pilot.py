"""Run the integer rotation-cover experiment on a saved, fixed target roster."""
import argparse
import csv
import ctypes
import hashlib
from decimal import Decimal
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.certificate_audit import scale_interval
from scipy.spatial.transform import Rotation

from benchmarks.fractional_pilot import groups
from benchmarks.rigid_quadratic import WEIGHT_SCALE, weighted_floor


def load_search(library, quadratic=False, local=False,taylor=False):
    dll=ctypes.CDLL(str(library.resolve()))
    fn=dll.rigid_reject_quadratic if quadratic else dll.rigid_reject
    if local:
        fn=dll.rigid_reject_combined if quadratic else dll.rigid_reject_local
    if taylor:
        fn=dll.rigid_reject_taylor
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr]
    if quadratic:
        fn.argtypes=fn.argtypes+[ptr,ctypes.c_int64]
    fn.restype=ctypes.c_int
    return fn


def load_cutoff(lib):
    """Bind the general rational-cutoff entry point of the integer pose cover."""
    fn = ctypes.CDLL(str(lib.resolve())).rigid_reject_at
    ptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    fn.argtypes = [ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,
                   ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn



def source_grids(cache,fasta,target,models,scale):
    from benchmarks.cif_trace import read_trace
    seq=''.join((fasta/(target+'.fasta')).read_text().splitlines()[1:])
    coords=[];origins=[]
    for row in models:
        raw=(cache/(row['sha256']+'.cif')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['sha256']: raise ValueError('source checksum mismatch')
        _,dec,x=read_trace(raw,seq)
        if x is None: raise ValueError('reference correspondence lost')
        g=np.array([[int((Decimal(v)*scale).to_integral_value()) for v in site] for site in dec],dtype=np.int64)
        origin=(g.min(axis=0)+g.max(axis=0))//2
        coords.append(np.ascontiguousarray(g-origin));origins.append(origin)
    return coords,origins


def upper_scale(length,grid):
    if length<30:
        return scale_interval(length)[1]*(grid//10000)
    return isqrt(9*grid**2*(2*length-1)//50)+1-5*grid//2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('roster',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--size',type=int)
    p.add_argument('--nodes',type=int,default=20000)
    p.add_argument('--translation-depth',type=int,default=9)
    p.add_argument('--seed',type=int,default=20261207)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--quadratic',action='store_true')
    mode.add_argument('--local-quadratic',action='store_true')
    mode.add_argument('--combined',action='store_true')
    mode.add_argument('--taylor',action='store_true')
    p.add_argument('--grid',type=int,choices=(10000,100000),default=10000)
    p.add_argument('--fasta',type=Path)
    args=p.parse_args()
    if args.grid!=10000 and args.fasta is None: p.error('finer grids need original decimals and target FASTA')
    fn=load_search(args.library,args.quadratic or args.combined,args.local_quadratic or args.combined,args.taylor)
    manifest=groups()
    loaded={};origins={}
    with args.roster.open() as src:
        rows=list(csv.DictReader(src))
    if args.size is not None:
        indices=np.random.default_rng(args.seed).choice(len(rows),min(args.size,len(rows)),replace=False)
        rows=[rows[k] for k in indices]
    with args.output.open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('target i j d_upper rejected rotations translations empty_boxes depth seconds'.split())
        for row in rows:
            target=row['target']
            i,j=int(row['i']),int(row['j'])
            if target not in loaded:
                if args.fasta is not None:
                    loaded[target],origins[target]=source_grids(args.cache,args.fasta,target,manifest[target],args.grid)
                else:
                    loaded[target]=[np.ascontiguousarray(np.load(args.cache/(r['sha256']+'.grid.npy')),dtype=np.int64) for r in manifest[target]]
                    origins[target]=np.zeros((len(loaded[target]),3),dtype=np.int64)
            x,y=loaded[target][i],loaded[target][j]
            if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3:
                raise ValueError('expected matching L by 3 coordinate grids')
            dhi=upper_scale(len(x),args.grid)
            stats=np.zeros(4,dtype=np.int64)
            t=perf_counter()
            extra=[]
            if args.quadratic or args.combined:
                quat=[int(row[key]) for key in ('qx','qy','qz','qw')]
                trans=np.array([int(row[key]) for key in ('tx','ty','tz')])
                rot=Rotation.from_quat(quat).as_matrix()
                residual=((x+origins[target][i])@rot+trans*(args.grid//10000)-origins[target][j]-y)/dhi
                w=np.rint(WEIGHT_SCALE/(1+(residual**2).sum(axis=1))**2).astype(np.int64)
                extra=[w,min(2**62,weighted_floor(x,y,w))]
            status=fn(x,y,len(x),dhi,args.nodes,args.translation_depth,stats,*extra)
            if status not in (0,1):
                raise ValueError('out of declared integer domain')
            writer.writerow([target,i,j,dhi,status,*stats,perf_counter()-t])
            out.flush()


if __name__=='__main__':
    main()
