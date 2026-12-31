"""Recheck threshold-near NMR poses at source coordinate and scale precision."""
import argparse
import csv
import gzip
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.joint_consensus import integer_matrix
from benchmarks.nmr_thresholds import classification
from benchmarks.remaining_poses import explore
from benchmarks.rigid_pilot import upper_scale
from benchmarks.test_split import rna_scale,SEED


def run(a):
    decided=set()
    for file in a.prior:
        with file.open() as f:
            for row in csv.DictReader(f):
                if int(row.get('rejected',0)) or int(row.get('accepted',0)):
                    decided.add(tuple(row[k] for k in ('target','kind','a','b')))
    with gzip.open(a.source,'rt') as f: records=list(csv.DictReader(f))
    with np.load(a.cache) as data,a.out.open('x') as dest:
        w=csv.writer(dest,lineterminator='\n')
        w.writerow('target kind a b accepted lower_num lower_den qx qy qz qw tx ty tz translation_den'.split())
        for row in records:
            lo=int(row['lower_num'])/int(row['lower_den'])
            if classification(row)!='U' or lo<a.min_score or tuple(row[k] for k in ('target','kind','a','b')) in decided:continue
            target=row['target'];n=len(data[target+'_models']);L=data[target+'_native'].shape[1]
            x=np.concatenate((data[target+'_native'],data[target+'_pred']))
            grid=data[target+'_medium'];i=int(row['a'])-1;j=int(row['b'])-1 if row['kind']=='native' else n+int(row['b'])
            d=rna_scale(L) if a.scale_grid is None else a.scale_grid/10000
            _,r,t,_,_=explore(x[i],x[j],d,np.random.default_rng([SEED,i,j]),48,100)
            quat=np.rint(Rotation.from_matrix(r).as_quat()*1e10).astype(np.int64)
            den,mat=integer_matrix(quat)
            shift=np.rint(t*10**5).astype(np.int64)
            diff=grid[i].astype(object)@mat+(shift.astype(object)-grid[j].astype(object))*den
            unit=10**12
            # Positive test: radius rounded up including both original-grid errors.
            # The scale is in 1/100000-A units; increasing the scale would be unsafe.
            dlo=upper_scale(L,100000)-int(L>=30) if a.scale_grid is None else a.scale_grid*10
            total=0
            for rr in diff:
                radius=isqrt(sum(int(v)**2 for v in rr))//den+3
                total+=unit*dlo*dlo//(dlo*dlo+radius*radius)
            w.writerow([target,row['kind'],row['a'],row['b'],int(5*total>=4*L*unit),total,L*unit,*quat,*shift,10**5])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','source','out'):p.add_argument(k,type=Path)
    p.add_argument('--scale-grid',type=int)
    p.add_argument('--min-score',default=.798,type=float)
    p.add_argument('--prior',nargs='*',type=Path,default=[])
    run(p.parse_args())
