"""Try the globally optimal weighted-pose condition on the named difficult controls."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.weight_curvature import solve
from benchmarks.weight_pose_probe import coordinate_pair
from benchmarks.weight_stationary import StationaryBox


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--cap',type=int,default=1000)
    p.add_argument('--r-only',action='store_true')
    args=p.parse_args()
    run=[]
    base=Path('results/extended_study')
    with gzip.open(base/'weight_R2454_anchor_replay.csv.gz','rt') as f,np.load('/tmp/metrictm-md/R2454_300k.npz') as arc:
        for r in csv.DictReader(f):
            if (r['i'],r['j']) in {('82','85'),('224','816')}:
                x=arc['grid']
                run.append(('R2454',r['archive_i'],r['archive_j'],180000,x[int(r['i'])],x[int(r['j'])],1,r))
    if not args.r_only:
        with (base/'weight_nmr_controls.csv').open() as f:
            for r in csv.DictReader(f):
                t,a,b=r['target'],int(r['a']),int(r['b'])
                x,y=coordinate_pair(t,a,b)
                run.append((t,a,b,int(r['d_ticks']),x,y,0,r))
    with args.out.open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['target','a','b','d_ticks','cap','excluded','nodes','leaves','pending','mean_root_width',
                    'best_pose_lower','seconds'])
        for t,a,b,d,x,y,rounding,r in run:
            start=perf_counter()
            stationary=StationaryBox(x,y,d,rounding)
            details={}
            neg,nodes,leaves,pending,width=solve(x,y,d,rounding,r['lo'].split(),r['hi'].split(),int(r['bins']),
                                               args.cap,3,True,details,stationary)
            w.writerow([t,a,b,d,args.cap,int(neg),nodes,leaves,pending,width,
                        details.get('best_pose',0)/(len(x)*10**12),perf_counter()-start]);f.flush()


if __name__=='__main__':
    main()
