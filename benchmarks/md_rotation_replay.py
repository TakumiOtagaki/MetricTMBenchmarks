"""Replay rotation certificates from exact decimal integers with stored feasible permutations."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from time import process_time,perf_counter

import numpy as np

from benchmarks.test_split import SEED


def run(source,labels,layer,library,out,sample,positive):
    with np.load(source) as z:
        ids=z['model_id'];raw=z['raw_decimal'];unit=z['raw_unit']
        reference=z['coarse']
    grid=np.empty_like(reference)
    for h in range(len(raw)):
        scale=int(unit[h])
        arr=raw[h].astype(object)*10000
        quotient,rem=arr//scale,arr%scale
        grid[h]=quotient+(2*rem>scale)+((2*rem==scale)&(quotient%2==1))
    np.testing.assert_array_equal(reference,grid)
    grid-=((grid.min(axis=1)+grid.max(axis=1))//2)[:,None,:]
    with np.load(labels) as z:
        orig=z['state'];np.testing.assert_array_equal(ids,z['id'])
    with np.load(layer) as z:
        roster=z['flat'].copy();yes=z['negative'].astype(bool);perms=z['permutation']
        cap,depth,boxes=int(z['cap']),int(z['levels']),int(z['boxes'])
    if not np.all(np.sort(perms,axis=1)==np.arange(22)):raise ArithmeticError('Invalid stored permutation')
    lib=ctypes.CDLL(str(library.resolve()))
    if lib.md_rotation_length()!=22 or lib.md_rotation_scale()!=6000:raise ValueError('Incompatible native checker')
    fn=lib.md_rotation_edges
    p=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    p32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fn.argtypes=[p,p,p32,ctypes.c_int,ctypes.c_int,ctypes.c_int,p]
    fn.restype=ctypes.c_int
    negatives=np.flatnonzero(yes);rng=np.random.default_rng(SEED)
    if sample and sample<len(negatives):negatives=np.sort(rng.choice(negatives,sample,replace=False))
    cases=[(int(roster[k]),np.ascontiguousarray(perms[k],dtype=np.int32),1) for k in negatives]
    if positive:
        known=np.flatnonzero(orig==1)
        if positive<len(known):known=rng.choice(known,positive,replace=False)
        cases.extend((int(k),np.ascontiguousarray(rng.permutation(22),dtype=np.int32),0) for k in known)
    n=len(ids);start=np.arange(n,dtype=np.int64);start=n*start-start*(start+1)//2
    digest=hashlib.sha256();nodes=0;cpu=process_time();clock=perf_counter()
    for flat,perm,wanted in cases:
        i=np.searchsorted(start,flat,side='right')-1;j=i+1+flat-start[i]
        stats=np.zeros(5,dtype=np.int64)
        result=fn(grid[i],grid[j],perm,cap,depth,boxes,stats)
        if result!=wanted:raise ArithmeticError(f'Independent check differs at {ids[i]} {ids[j]}')
        nodes+=int(stats[0]);digest.update(np.array([int(flat),wanted,*stats],dtype='<i8').tobytes())
    meta=dict(source_models=len(ids),source_grid_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
              total_reported_cuts=int(yes.sum()),replayed_cuts=len(negatives),known_feasible_controls=len(cases)-len(negatives),
              nodes=nodes,decision_stats_sha256=digest.hexdigest(),integer_root_and_rodrigues=True,
              process_cpu_s=process_time()-cpu,wall_s=perf_counter()-clock)
    out.write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','labels','layer','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--sample',type=int);p.add_argument('--positive',type=int,default=0)
    a=p.parse_args();run(a.source,a.labels,a.layer,a.library,a.output,a.sample,a.positive)
