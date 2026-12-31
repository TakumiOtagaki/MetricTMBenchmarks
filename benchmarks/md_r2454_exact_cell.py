"""Classify original milliangstrom R2454 pairs with exact source and refined Taylor centers."""
import argparse
import csv
import ctypes
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor


def run(a):
    with np.load(a.source) as z:ids=list(z['model_id']);raw=z['raw_decimal'];unit=z['raw_unit']
    fn=ctypes.CDLL(str(a.library.resolve())).md_exact_stationary
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS');I=ctypes.c_int64
    fn.argtypes=[ptr,ptr,I,I,ctypes.c_int,ptr,I,I,I,ptr];fn.restype=ctypes.c_int
    with a.output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('archive_i archive_j certified cutoff units_per_A weighted_sse_floor weights rotations translations refined_translation_boxes deepest_rotation cpu_s'.split());f.flush()
        for left,right in a.pairs:
            i,j=ids.index(left),ids.index(right)
            if unit[i]!=1000 or unit[j]!=1000:raise ValueError('Original exact milliangstrom grid required')
            x0,y0=raw[i],raw[j]
            x0=x0-(x0.max(0)+x0.min(0))//2;y0=y0-(y0.max(0)+y0.min(0))//2
            if a.swap_axes:x0=x0[:,[1,2,0]];y0=y0[:,[2,0,1]]
            m=min(1000,10**7//max(abs(x0).max(),abs(y0).max()))
            x=np.ascontiguousarray(x0*m,np.int64);y=np.ascontiguousarray(y0*m,np.int64)
            d=600*m;wt=np.ones((1,22))
            xf,yf=x.astype(float)/d,y.astype(float)/d
            for _ in range(80):
                r,t=poses(xf,yf,wt);wt=(1+np.square(xf@r[0]+t[0]-yf).sum(axis=1)[None,:])**-2
            wt=np.ascontiguousarray(np.rint(1024*wt[0]),np.int64)
            E=min(2**62,weighted_floor(x,y,wt));s=np.zeros(4,np.int64);start=process_time()
            val=fn(x,y,d,a.nodes,a.depth,wt,E,a.cutoff.numerator,a.cutoff.denominator,s)
            if val not in (0,1):raise ArithmeticError('Exact Taylor kernel could not accept the source coordinates')
            w.writerow((left,right,-val,str(a.cutoff),1000*m,E,' '.join(map(str,wt)),*s,process_time()-start));f.flush()
            print(left,right,-val,tuple(s),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','library','output'):p.add_argument(n,type=Path)
    p.add_argument('--pairs',nargs=2,action='append',type=int,required=True)
    p.add_argument('--nodes',type=int,default=200000);p.add_argument('--depth',type=int,default=25)
    p.add_argument('--cutoff',type=Fraction,default=Fraction(4,5));p.add_argument('--swap-axes',action='store_true')
    a=p.parse_args();run(a)
