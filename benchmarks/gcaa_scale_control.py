"""Hold a random GCAA subset fixed while varying the scale in the TM-score kernel."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.closest_pool import survivors
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.curvature_catalogue import call
from benchmarks.fractional_certified import features,table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_positive_audit import fine_witness
from benchmarks.fractional_quantized import UNIT
from benchmarks.md_top_pairs import box_test
from benchmarks.remaining_poses import poses
from benchmarks.test_split import SEED


def run(a):
    with np.load(a.source) as archive:raw=archive['xyz_milli']
    if hashlib.sha256(raw.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
        raise ValueError('incorrect archive')
    ids=np.sort(np.random.default_rng(a.seed).choice(len(raw),a.size,replace=False))
    x=raw[ids]*10
    fine=raw[ids]*1000
    i,j=np.triu_indices(a.size,1)
    edges=full_edges(8);edge_ids={tuple(p):k for k,p in enumerate(edges)}
    lengths=features(x,edges)
    rng=np.random.default_rng(SEED)
    slots=np.array([[edge_ids[tuple(sorted(p))] for p in rng.permutation(8).reshape(4,2)] for _ in range(8)])
    fn=load_kernel(a.curvature)
    rigid=box_test(a.library)
    a.output.mkdir(parents=True,exist_ok=False)
    np.savetxt(a.output/'roster.txt',ids,fmt='%d')
    handle=gzip.open(a.output/'pairs.csv.gz','xt') if a.compressed else (a.output/'pairs.csv').open('x')
    with handle as stream,(a.output/'stages.csv').open('x') as summary:
        w=csv.writer(stream,lineterminator='\n');s=csv.writer(summary,lineterminator='\n')
        w.writerow('scale_milli frame_i frame_j label stage'.split())
        s.writerow('scale_milli pairs fixed_R assignment_R fit_A curvature_R curvature_A pose_cover_R U process_cpu_s'.split())
        for dm in a.scales:
            start=process_time()
            lut=table(int(lengths.max()),10*dm,8)
            survivors_fixed=survivors(lengths,i,j,slots,lut,8*UNIT//5)
            stage=np.full(len(i),'fixed_R',dtype='<U16')
            h=np.zeros((8,8),np.int64)
            for k in survivors_fixed:
                weights=lut[np.abs(lengths[i[k]]-lengths[j[k]])//8]
                h[edges[:,0],edges[:,1]]=h[edges[:,1],edges[:,0]]=weights
                u,v=linear_sum_assignment(h,maximize=True)
                stage[k]='assignment_R' if 5*int(h[u,v].sum())>2*8*UNIT else 'U'
            for k in np.flatnonzero(stage=='U'):
                xi,yi=fine[[i[k],j[k]]].astype(float)/10**6
                ww=np.ones((1,8))
                for _ in range(15):
                    r,t=poses(xi,yi,ww)
                    sq=((xi@r[0]+t[0]-yi)/(dm/1000))**2
                    scores=1/(1+sq.sum(axis=1))
                    if scores.mean()>=.8:
                        num,den,_,_=fine_witness(fine[i[k]],fine[j[k]],r[0],t[0],dm*1000)
                        if 5*num>=4*den:
                            stage[k]='fit_A'
                            break
                    ww=scores[None,:]**2
                if stage[k]!='U':continue
                # Original milliangstroms are exact and each equals 100 ticks here.
                xx,yy=np.ascontiguousarray(raw[ids[[i[k],j[k]]]]*100)
                for cap in [64,4096]:
                    label,_,_,_=call(fn,xx,yy,dm*100,dm*100,cap,rounding=0)
                    if label!='U':
                        stage[k]='curvature_'+label
                        break
                if stage[k]=='U':
                    xx=xx-(xx.max(axis=0)+xx.min(axis=0))//2
                    yy=yy-(yy.max(axis=0)+yy.min(axis=0))//2
                    stats=np.zeros(4,np.int64)
                    flag=rigid(xx,yy,8,dm*100,30000,23,stats,4,5,4)
                    if flag not in (0,1):raise ValueError('invalid cover')
                    if flag:stage[k]='pose_cover_R'
            for k,v in enumerate(stage):w.writerow([dm,ids[i[k]],ids[j[k]],v[-1],v])
            s.writerow([dm,len(i),*[int((stage==v).sum()) for v in
                      ['fixed_R','assignment_R','fit_A','curvature_R','curvature_A','pose_cover_R','U']],process_time()-start])
            summary.flush();stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','curvature','library','output'):p.add_argument(name,type=Path)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--compressed',action='store_true')
    p.add_argument('--seed',type=int,default=20261207)
    p.add_argument('--scales',nargs='+',type=int,default=[300,600,1200,2000])
    a=p.parse_args()
    if not 2<=a.size<=28560 or not all(1<=d<=5000 for d in a.scales):p.error('unsupported cohort or scale')
    run(a)
