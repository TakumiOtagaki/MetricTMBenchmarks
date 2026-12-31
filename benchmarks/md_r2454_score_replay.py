"""Recompute every required score-space exclusion from a finer source-derived coordinate grid."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.curvature_benchmark import load_kernel


def run(a):
    start=process_time()
    with np.load(a.source) as z:
        ids=z['model_id'];raw=z['raw_decimal'].astype(object);unit=z['raw_unit'].astype(object)[:,None,None]
    num=raw*10**6
    exact=((num%unit)==0).all(axis=(1,2))
    quo,rem=num//unit,num%unit
    grid=np.ascontiguousarray(quo+(2*rem>unit)+((2*rem==unit)&(quo%2==1)),dtype=np.int64)
    n=len(ids);index={int(v):i for i,v in enumerate(ids)}
    required={}
    for path in a.cases:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r['answer']!='R':continue
                i,j=sorted((index[int(r['archive_i'])],index[int(r['archive_j'])]))
                h=n*i-i*(i+1)//2+j-i-1
                if int(r['flat'])!=h:raise ArithmeticError('Source ID mismatch')
                cap=int(r['cap'])
                if h not in required or cap<required[h][2]:required[h]=i,j,cap
    fn=load_kernel(a.library,variable_cutoff=True)
    zeros=np.zeros(22,np.int64);ones=np.ones(22,np.int64)
    weights=np.zeros(22,np.int64);q=np.zeros(4,np.int64);s=np.zeros(8,np.int64)
    with gzip.open(a.folder/'score_source_replay.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('flat archive_i archive_j rounding cap nodes replayed'.split())
        count=nodes=rounded=0
        for h,(i,j,cap) in sorted(required.items()):
            rounding=int(not(exact[i] and exact[j]));rounded+=rounding
            for m in sorted({cap,max(cap,min(10000,4*cap)),max(cap,min(10000,16*cap))}):
                v=fn(grid[i],grid[j],22,600000,rounding,m,zeros,ones,1,1,0,s,weights,q,4,5)
                if v not in (0,1):raise ArithmeticError('Invalid source range or score certificate')
                nodes+=int(s[0])
                if v:break
            count+=v;w.writerow((h,ids[i],ids[j],rounding,m,s[0],v))
            if (count+1)%5000==0:f.flush()
    meta={'requested':len(required),'replayed':count,'open':len(required)-count,'needed_coordinate_rounding':rounded,
          'score_nodes':nodes,'grid_units_per_angstrom':10**6,'grid_sha256':hashlib.sha256(grid.tobytes()).hexdigest(),
          'process_cpu_s':process_time()-start}
    (a.folder/'score_source_replay.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','library','folder'):p.add_argument(k,type=Path)
    p.add_argument('cases',type=Path,nargs='+');run(p.parse_args())
