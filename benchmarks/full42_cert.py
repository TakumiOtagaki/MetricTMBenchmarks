"""Verify all 481992 RNA pairs independently of the tested scoring routines."""
import argparse, csv, sys
from pathlib import Path
from time import process_time
from fractions import Fraction
import numpy as np

def tasks(work):
    shards = {'3D0X':30,'4P8Z':13,'9OBM':13,'1SCL':3,'2KUW':2,'1RMN':2,'6W3M':2}
    for t in sorted(work.glob('cache/*.npy'),key=lambda p:(-shards.get(p.stem,1),p.stem)):
        n = shards.get(t.stem,1)
        for r in range(n):
            yield t.stem,r,n

def run(work,num):
    t,r,n=list(tasks(work))[num]
    print(t,r,n,flush=True)
    from benchmarks.complete_threshold import pool, warm, load_cutoff
    from benchmarks.curvature_benchmark import load_kernel
    from benchmarks.stationary_cover import StationaryCover
    from benchmarks.test_split import SEED
    opts = argparse.Namespace(exact=False,rotation_kernels=work/'kern',rotation_nodes=1500,rotation_depth=9,
        translation_splits=1,curvature_max_sites=192,curvature_nodes=256,stationary_nodes=8000,
        stationary_depth=19,multistart=False,nodes=10000,coarse_depth=23,fine_nodes=300000,
        fine_depth=25,mode=4)
    rigid = load_cutoff(work/'rigid.so')
    curvature = load_kernel(work/'curvature.so')
    stationary = StationaryCover(work/'stationary.so')
    warm()
    coords=np.load(work/'cache'/(t+'.npy'))
    dec=np.load(work/'cache'/(t+'.npz'))['decimal']
    assert np.array_equal(dec.astype(float),coords)
    arrays=dict(coords=coords,decimals=dec)
    points=[Fraction(str(c)) for c in dec.flat]
    for key,k in [('coarse',10000),('medium',100000),('fine',1000000)]:
        arrays[key]=np.array([round(x*k) for x in points],dtype=np.int64).reshape(coords.shape)
    indices=tuple(a[r::n].copy() for a in np.triu_indices(152,1))
    start=process_time()
    i,j,status,stage,*_=pool(arrays,SEED+int(t,36),False,rigid,opts,
                    stationary=stationary,curvature=curvature,pairs=indices)
    cpu=process_time()-start
    with (work/'cert'/f'{num}.time').open('w') as f:
        csv.writer(f,lineterminator='\n').writerow([t,num,cpu])
    with (work/'cert'/f'{num}.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        for a,b,s,label in zip(i,j,status,stage):
            w.writerow([t,a,b,{-1:'R',0:'U',1:'A'}[s],label])

if __name__=='__main__':
    work=Path(sys.argv[1])
    if len(sys.argv)>2:
        run(work,int(sys.argv[2]))
    else:
        print(len(list(tasks(work))))
