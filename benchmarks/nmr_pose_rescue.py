"""Search for concrete threshold-reaching poses among initially open NMR comparisons."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from benchmarks.certificate_audit import lower_bound,scale_interval
from benchmarks.nmr_thresholds import classification
from benchmarks.remaining_poses import explore
from benchmarks.test_split import SEED,rna_scale


def run(a):
    with np.load(a.cache) as data,gzip.open(a.source,'rt') as f,a.output.open('x') as dest:
        w=csv.writer(dest,lineterminator='\n')
        w.writerow('target kind a b accepted lower_num lower_den qx qy qz qw tx ty tz'.split())
        last=None
        for row in csv.DictReader(f):
            if classification(row)!='U':continue
            target=row['target']
            if last!=target:
                x=np.concatenate((data[target+'_native'],data[target+'_pred']));grid=data[target+'_grid']
                N=len(data[target+'_models']);L=x.shape[1];last=target
                d=rna_scale(L) if a.scale_grid is None else a.scale_grid/10000
                dlo=scale_interval(L)[0] if a.scale_grid is None else a.scale_grid
            i=int(row['a'])-1;j=int(row['b'])-1 if row['kind']=='native' else N+int(row['b'])
            rng=np.random.default_rng([SEED,int(target,36),i,j])
            _,r,t,_,_=explore(x[i],x[j],d,rng,32,48)
            num,q,tr=lower_bound(grid[i],grid[j],r,t,dlo)
            den=L*10**6
            w.writerow([target,row['kind'],row['a'],row['b'],int(5*num>=4*den),num,den,*q,*tr])
            dest.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','source','output'):p.add_argument(name,type=Path)
    p.add_argument('--scale-grid',type=int)
    run(p.parse_args())
