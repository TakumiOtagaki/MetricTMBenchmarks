"""Derive independent rational pose witnesses for every confirmed pair in a full-pool graph."""
import argparse
import csv
import gzip
import json
from itertools import combinations
from pathlib import Path
from time import process_time
import numpy as np

from benchmarks.fractional_positive_audit import best_fit,fit_rt
from benchmarks.md_r2454_adaptive_edges import radius_score
from benchmarks.md_r2454_poses import search
from benchmarks.test_split import SEED


def run(source,labels,out):
    with np.load(source) as z:
        ids=z['model_id'];raw=z['raw_decimal'].astype(object);unit=z['raw_unit'];x=z['raw_decimal']/unit[:,None,None]
    with np.load(labels) as z:
        np.testing.assert_array_equal(ids,z['id']);flat=np.flatnonzero(z['state']==1)
    n=len(x);start=np.arange(n,dtype=np.int64);start=n*start-start*(start+1)//2
    ia=np.searchsorted(start,flat,side='right')-1;ja=ia+1+flat-start[ia]
    pivot=int(np.random.default_rng(SEED).integers(n))
    rc,tc,_=fit_rt(x,x[pivot:pivot+1],np.ones((1,22,1)))
    triple=np.array(list(combinations(range(22),3)))
    initial=np.zeros((len(triple)+1,22));initial[np.arange(len(triple))[:,None],triple]=1;initial[-1]=1
    kinds={};min_lo=None;tick=process_time()
    with gzip.open(out,'wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('flat archive_i archive_j method lower_num lower_den qx qy qz qw tx ty tz shift_den'.split())
        for m in range(0,len(flat),256):
            aa,bb=ia[m:m+256],ja[m:m+256]
            _,rr,tt=best_fit(x[aa],x[bb],.6)
            for k,(i,j) in enumerate(zip(aa,bb)):
                name='pairwise'
                lo,den,q,t=radius_score(raw[i],unit[i],raw[j],unit[j],rr[k],tt[k])
                if 5*lo<4*den:
                    r=rc[i]@rc[j].T;shift=(tc[i]-tc[j])@rc[j].T
                    lo,den,q,t=radius_score(raw[i],unit[i],raw[j],unit[j],r,shift);name='common-frame'
                if 5*lo<4*den:
                    rng=np.random.default_rng([SEED,int(ids[i]),int(ids[j])])
                    _,r,shift=search(x[i],x[j],initial,rng.choice(len(triple),24,replace=False))
                    lo,den,q,t=radius_score(raw[i],unit[i],raw[j],unit[j],r,shift);name='triple-start'
                if 5*lo<4*den:raise ArithmeticError(f'No independent witness for {ids[i]}, {ids[j]}')
                min_lo=lo if min_lo is None else min(min_lo,lo)
                kinds[name]=1+kinds.get(name,0)
                w.writerow((flat[m+k],ids[i],ids[j],name,lo,den,*q,*t,10**8))
    meta=dict(verified_positive=len(flat),proposal_methods=kinds,least_pose_floor=min_lo,denominator=22*10**12,
              process_cpu_s=process_time()-tick)
    out.with_name(out.name.removesuffix('.csv.gz')+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','labels','output'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.source,a.labels,a.output)
