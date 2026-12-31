"""Apply the score-space cover to sparse upper-triangle indices in the full R2454 pool."""
import argparse
import csv
import hashlib
import json
from time import process_time,perf_counter
from pathlib import Path

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.curvature_catalogue import call


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--roster',type=Path,nargs='*',default=[],help='test only still-open pairs from these CSVs')
    p.add_argument('--skip-done',type=Path,nargs='*',default=[],
                   help='skip pairs already certified in scored or rigid CSVs')
    p.add_argument('--priority-open',type=Path,help='start with still-open attempts in a rigid CSV')
    p.add_argument('--reverse',action='store_true',help='process highest flat index first')
    p.add_argument('--sample',type=int,default=720,help='0 tests every eligible edge')
    p.add_argument('--seed',type=int,default=20261209)
    p.add_argument('--adaptive',type=int,choices=(1,2,3),default=1,help='1 chord/curvature; 2 stationary budget; 3 stationary budget with aggregate cutoff')
    p.add_argument('--caps',type=int,nargs='+',default=[8,64])
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature.so'))
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/R2454_full_grids.npz'))
    a=p.parse_args()
    wall,cpu=perf_counter(),process_time()
    with np.load(a.grid) as f:
        g,ids=f['rigid'],f['model_id']
        assert str(f['source_sha256'])=='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685'
    n=len(ids)
    with np.load(a.labels) as f:
        np.testing.assert_array_equal(ids,f['id']);states=f['state']
    pending=np.flatnonzero(states==0)
    if a.roster:
        by={v:i for i,v in enumerate(ids)}
        wanted=set()
        for path in a.roster:
            answers={}
            with path.open() as f:
                for r in csv.DictReader(f):
                    if 'flat' in r:
                        answers[int(r['flat'])]=r.get('answer','U')
                    else:
                        i,j=sorted((by[int(r['archive_i'])],by[int(r['archive_j'])]))
                        wanted.add(i*(2*n-1-i)//2+j-i-1)
            wanted.update(k for k,v in answers.items() if v=='U')
        pending=np.intersect1d(pending,list(wanted))
    if a.skip_done:
        by={v:i for i,v in enumerate(ids)}
        solved=set()
        for path in a.skip_done:
            with path.open() as f:
                for row in csv.DictReader(f):
                    if row.get('answer') not in {'A','R'} and row.get('certified') not in {'-1','1'}:
                        continue
                    if 'flat' in row:solved.add(int(row['flat']))
                    else:
                        i,j=sorted((by[int(row['archive_i'])],by[int(row['archive_j'])]))
                        solved.add(i*(2*n-1-i)//2+j-i-1)
        pending=np.setdiff1d(pending,list(solved))
    rng=np.random.default_rng(a.seed)
    if 0<a.sample<len(pending):pending=rng.choice(pending,a.sample,replace=False)
    if a.reverse:pending=pending[::-1]
    if a.priority_open:
        by={v:i for i,v in enumerate(ids)}
        first=set()
        with a.priority_open.open() as f:
            for row in csv.DictReader(f):
                if row.get('certified')!='0':continue
                i,j=sorted((by[int(row['archive_i'])],by[int(row['archive_j'])]))
                first.add(i*(2*n-1-i)//2+j-i-1)
        selected=np.isin(pending,list(first))
        pending=np.concatenate((pending[selected],pending[~selected]))
    starts=np.arange(n,dtype=np.int64)*(2*n-1-np.arange(n,dtype=np.int64))//2
    fn=load_kernel(a.lib)
    with a.out.open('x') as f:
        w=csv.writer(f);w.writerow('flat archive_i archive_j cap answer nodes seconds weights quaternion lower'.split());f.flush()
        for h in pending:
            i=np.searchsorted(starts,h,side='right')-1;j=i+1+h-starts[i]
            for cap in a.caps:
                witness={}
                status,nodes,dt,_=call(fn,g[i],g[j],180000,180000,cap,witness=witness,adaptive=a.adaptive)
                w.writerow((h,ids[i],ids[j],cap,status,nodes,dt,
                            witness.get('weights',''),witness.get('quaternion',''),witness.get('lower','')))
                if status!='U':break
            f.flush()
    meta=dict(labels=str(a.labels),input_state_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
              source='original R2454 archive coordinates, rounded to 300,000 ticks per angstrom',
              cap=a.caps,adaptive=a.adaptive,sample=a.sample,seed=a.seed,edges=len(pending),skip_done=list(map(str,a.skip_done)),
              priority_open=str(a.priority_open) if a.priority_open else None,reverse=a.reverse,wall_s=perf_counter()-wall,
              process_s=process_time()-cpu)
    a.out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
