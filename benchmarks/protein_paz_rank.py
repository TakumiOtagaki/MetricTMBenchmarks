"""Compare the two certified nearest-neighbor criteria for the deposited 2L5D ensemble."""
import argparse
import csv
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.casp16_rank_summary import exact_pose
from benchmarks.closest_pool import attained
from benchmarks.closest_protein_replay import canonical_floor,action,dot
from benchmarks.external_protein_graph import PairCover
from benchmarks.fractional_positive_audit import FINE,d_lower,quantize
from benchmarks.fractional_quantized import scale_upper
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import determinant
from benchmarks.closest_leverage import conditional_upper

PAIRS=[(2,4),(0,2)]  # zero-based input IDs for deposited conformer numbers 3-5 and 1-3.


def horn_interval(x,y):
    # Exact source millangstroms. Linear centering with numerator L gives
    # H=L X^T Y−(sum X)(sum Y)^T and SSE=(S−2 lambda_max)/L.
    L=len(x);a=np.array([[int(v*1000) for v in row] for row in x],dtype=object)
    b=np.array([[int(v*1000) for v in row] for row in y],dtype=object)
    if np.any(a!=x*1000) or np.any(b!=y*1000):raise ValueError('native coordinate precision exceeds three decimals')
    sx=a.sum(axis=0);sy=b.sum(axis=0);H=L*(a.T@b)-np.outer(sx,sy)
    E=L*sum(int(v) for v in (a*a+b*b).flat)-sx@sx-sy@sy
    tr=H.trace();z=[H[1,2]-H[2,1],H[2,0]-H[0,2],H[0,1]-H[1,0]]
    K=np.empty((4,4),dtype=object);K[0,0]=tr;K[0,1:]=K[1:,0]=z
    eye=np.eye(4,dtype=object);K[1:,1:]=H+H.T-np.eye(3,dtype=object)*tr
    # Test lambda_upper I-K positive definite. Exact bisection brackets
    # lambda_max, including possible repeated largest eigenvalues.
    scale=10**6
    bound=int(np.max(np.abs(K).sum(axis=1)))*scale+1
    lo,hi=-bound,bound
    while hi-lo>1:
        m=(lo+hi)//2;M=m*eye-scale*K
        if all(determinant(M[:k,:k])>0 for k in range(1,5)):hi=m
        else:lo=m
    D=10**12
    low_square=max(0,(E*scale-2*hi)*D*D//(L*L*scale*10**6))
    hi_square=max(0,-((-(E*scale-2*lo)*D*D)//(L*L*scale*10**6)))
    return isqrt(low_square),isqrt(hi_square)+1


def read_frac(z,i):return np.vectorize(F,otypes=[object])(z['decimals'][i])


def run(a):
    z=np.load(a.source);ids=z['names'];x=z['coords'];fine=z['fine'];L=x.shape[1]
    d=max(.5,1.24*np.cbrt(L-15)-1.8);ds=F(d_lower(L,True,10**12),10**12)
    solver=PairCover(z,a.library)
    with (a.dest/'2L5D_comparison.csv').open('w') as f,(a.dest/'2L5D_residues.csv').open('w') as sites,(a.dest/'2L5D_upper_queries.csv').open('w') as log:
        sums=csv.writer(f,lineterminator='\n');sw=csv.writer(sites,lineterminator='\n');wr=csv.writer(log,lineterminator='\n')
        sums.writerow('model_a model_b min_RMSD_lower_A min_RMSD_upper_A attained_TM_floor12 optimum_TM_upper upper_strict qx qy qz qw tx_ticks_1e6_per_A ty_ticks_1e6_per_A tz_ticks_1e6_per_A'.split())
        sw.writerow('model_a model_b residue_label TM_pose_residual_A RMSD_pose_residual_A'.split())
        wr.writerow('model_a model_b cutoff_num cutoff_den nodes depth excluded rotations translations seconds'.split())
        for i,j in PAIRS:
            px,py=read_frac(z,i),read_frac(z,j)
            lo,hi=horn_interval(px,py)
            grid,pose=attained(x[i],x[j],fine[i],fine[j],d,d_lower(L,True,FINE));q=list(map(int,pose[:4]));t=[F(int(v),FINE) for v in pose[4:]]
            exact=exact_pose(px,py,q,t,ds)
            top=conditional_upper(fine[i],fine[j],d_lower(L,True,FINE),scale_upper(L,True,FINE),grid)
            if top is None or top<exact:raise ArithmeticError('invalid conditional upper')
            top=F(-((-top.numerator*10**6)//top.denominator),10**6);strict=0
            prepared=solver.prepare(i,j)
            for cap,depth,spacing in [(12000,20,1000),(50000,23,200),(90000,24,50),(250000,25,20),(300000,25,5)]:
                # Tighten from the attained witness, with a small positive
                # separation even when its ceiling is exceptionally close.
                lower_ticks=exact.numerator*10**6//exact.denominator
                c=((lower_ticks+spacing//2)//spacing+1)*spacing
                cut=F(c,10**6)
                if cut>=top:continue
                clock=perf_counter();flag,stats=solver.query(prepared,cut,cap,depth)
                wr.writerow([i+1,j+1,cut.numerator,cut.denominator,cap,depth,flag,stats[0],stats[1],perf_counter()-clock]);log.flush()
                if flag:top=cut;strict=1
            rms_r,rms_t=poses(x[i],x[j],np.ones((1,L)));rq,rt=quantize(rms_r[0],rms_t[0],FINE,10**8)
            for k,(a0,b0) in enumerate(zip(px,py),1):
                vals=[]
                for quat,trans in [(q,t),(list(map(int,rq)),[F(int(v),FINE) for v in rt])]:
                    norm=dot(quat,quat);e=[F(v,norm)+u-h for v,u,h in zip(action(a0,quat),trans,b0)]
                    vals.append(np.sqrt(float(dot(e,e))))
                sw.writerow([i+1,j+1,k,*[f'{v:.9f}' for v in vals]])
            sums.writerow([i+1,j+1,f'{lo//10**12}.{lo%10**12:012d}',f'{hi//10**12}.{hi%10**12:012d}',canonical_floor(exact),str(top),strict,*pose]);f.flush();sites.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','library','dest'):p.add_argument(name,type=Path)
    run(p.parse_args())
