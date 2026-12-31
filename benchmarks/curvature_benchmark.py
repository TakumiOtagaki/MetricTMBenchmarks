"""Benchmark native weighted-curvature certification against independently audited labels."""
import argparse
import csv
import ctypes
from fractions import Fraction
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.weight_pose_probe import coordinate_pair,direct_scores


def load_kernel(path,variable_cutoff=False):
    library=ctypes.CDLL(str(path.resolve()))
    fn=library.weight_curvature_cutoff if variable_cutoff else library.weight_curvature
    grid=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    I=ctypes.c_int64
    fn.argtypes=[grid,grid,ctypes.c_int,I,ctypes.c_int,I,grid,grid,I,ctypes.c_int,ctypes.c_int,grid,grid,grid]
    if variable_cutoff:fn.argtypes=fn.argtypes+[I,I]
    fn.restype=ctypes.c_int
    return fn


def measure(fn,x,y,d,rounding,cap,low,high,bins,adaptive):
    x,y=np.ascontiguousarray(x,dtype=np.int64),np.ascontiguousarray(y,dtype=np.int64)
    lo,hi=np.array(low,dtype=np.int64),np.array(high,dtype=np.int64)
    counts=np.zeros(8,np.int64);w=np.zeros(len(x),np.int64);q=np.zeros(4,np.int64)
    begin=perf_counter()
    state=fn(x,y,len(x),d,rounding,cap,lo,hi,bins,adaptive,1,counts,w,q)
    elapsed=perf_counter()-begin
    if state not in [0,1,2]:raise ValueError('data outside source-cover range')
    exact=None
    if state==2:
        if rounding:
            raise ValueError('positive pose needs separate source-grid uncertainty verification')
        xyz=direct_scores(x.astype(object),y.astype(object),d,w.tolist(),q.tolist())
        exact=sum(Fraction(a,b) for a,b in xyz)/len(x)
        if 5*exact<4:raise ArithmeticError('pose fails independent exact replay')
    return state,counts,elapsed,w,q,exact


def control_roster():
    base=Path('results/extended_study')
    with np.load('/tmp/metrictm-md/R2454_300k.npz') as arc:
        if str(arc['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('unexpected R2454 source')
        coords,names=arc['grid'],arc['model_id']
    with gzip.open(base/'weight_R2454_anchor_replay.csv.gz','rt') as fp:
        for row in csv.DictReader(fp):
            if row['anchor_pruned']=='1':continue
            i,j=int(row['i']),int(row['j'])
            if names[i]!=int(row['archive_i']) or names[j]!=int(row['archive_j']):
                raise ValueError('source archive ID mismatch')
            yield 'R2454',names[i],names[j],coords[i],coords[j],180000,1,row
    with (base/'weight_nmr_controls.csv').open() as f:
        for row in csv.DictReader(f):
            t=row['target'];a,b,d=map(int,(row['a'],row['b'],row['d_ticks']))
            x,y=coordinate_pair(t,a,b)
            yield t,a,b,x,y,d,0,row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--cap',type=int,default=50000)
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature.so'))
    p.add_argument('--unconditioned',action='store_true')
    p.add_argument('--only-hard',action='store_true')
    p.add_argument('--adaptive',type=int,choices=[0,1],default=1)
    args=p.parse_args()
    fn=load_kernel(args.lib)
    with args.out.open('x',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['target','a','b','n','d_ticks','rounding','initial_bounds','cap','state','nodes',
                    'closed_boxes','leaves','pending','sse_queries','skipped_contractions',
                    'source_attained_lower','seconds','weights','quaternion','pose_num','pose_den'])
        for t,a,b,x,y,d,rounding,row in control_roster():
            if args.only_hard and (t,int(a),int(b),d) not in {
                    ('R2454',745,812,180000),('2GV4',9,13,60000),('2QH2',1,2,200200)}:
                continue
            lo,hi=map(str.split,(row['lo'],row['hi']))
            scale=int(row['bins'])
            if args.unconditioned:
                lo=[0]*len(x);hi=[scale]*len(x)
            st,c,sec,w,q,r=measure(fn,x,y,d,rounding,args.cap,lo,hi,scale,args.adaptive)
            wr.writerow([t,a,b,len(x),d,rounding,'cube' if args.unconditioned else 'anchor',args.cap,
                         st,*c[:6],c[6]/(len(x)*10**9),sec,json.dumps(w.tolist()),json.dumps(q.tolist()),
                         r.numerator if r else '',r.denominator if r else '']);f.flush()


if __name__=='__main__':
    main()
