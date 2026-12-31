"""Apply the source-grid rotation-cell test to a frozen roster of possible R2454 edges."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np

from benchmarks.md_rotation_filter import RotationFilter


def run(source,labels,lib,output,nodes,depth,boxes,prior):
    engine=RotationFilter(source,lib)
    with np.load(labels) as z:
        ids=z['id'];state=z['state']
    np.testing.assert_array_equal(ids,engine.ids)
    for p in prior:
        with np.load(p) as z:
            neg=z['flat'][z['negative'].astype(bool)]
        if np.any(state[neg]==1):raise ArithmeticError('Contradiction with proven pose')
        state[neg]=-1
    flat=np.flatnonzero(state==0).astype(np.int32)
    n=len(ids)
    start=np.arange(n,dtype=np.int64)
    start=n*start-start*(start+1)//2
    i=np.searchsorted(start,flat,side='right')-1
    j=i+1+flat-start[i]
    rejected=np.zeros(len(i),dtype=np.uint8)
    perms=np.empty((len(i),22),dtype=np.uint8)
    visits=depthsum=0
    totals=np.zeros(3,dtype=np.int64)
    origin,clock=perf_counter(),process_time()
    kernel=0.
    for h,(a,b) in enumerate(zip(ids[i],ids[j])):
        no,stats,t,perm=engine.one(int(a),int(b),nodes,depth,boxes)
        rejected[h]=no;perms[h]=perm;kernel+=t
        visits+=int(stats[0]);depthsum+=int(stats[1]);totals+=stats[2:]
        if (h+1)%25000==0:print(h+1,int(rejected[:h+1].sum()),round(perf_counter()-origin,2),flush=True)
    np.savez_compressed(output,flat=flat,negative=rejected,permutation=perms,
                        cap=nodes,levels=depth,boxes=boxes)
    meta=dict(pairs=len(flat),certified_negative=int(rejected.sum()),remaining=int(len(flat)-rejected.sum()),
              visited_rotation_cells=visits,sum_of_max_depth=depthsum,clipped_packed=int(totals[0]),
              clipped_best_site_bin=int(totals[1]),clipped_best_site_box=int(totals[2]),
              nodes=nodes,rotation_depth=depth,translation_depth=boxes,kernel_elapsed_s=kernel,
              wall_s=perf_counter()-origin,process_cpu_s=process_time()-clock,
              flat_sha256=hashlib.sha256(flat.tobytes()).hexdigest(),
              states_sha256=hashlib.sha256(rejected.tobytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','labels','library','output'):p.add_argument(n,type=Path)
    p.add_argument('--nodes',type=int,default=1500);p.add_argument('--depth',type=int,default=9)
    p.add_argument('--boxes',type=int,default=1);p.add_argument('--prior',nargs='*',type=Path,default=[])
    a=p.parse_args();run(a.source,a.labels,a.library,a.output,a.nodes,a.depth,a.boxes,a.prior)
