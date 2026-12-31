"""Independently certify all original full-archive fractional exclusions from unrounded decimals."""
import argparse
import csv
import ctypes
import gzip
import hashlib
import json
from math import isqrt
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from benchmarks.md_r2454_cover import MANIFEST


def run(source,base,library,out):
    wall=perf_counter();clock=process_time()
    with np.load(source) as z:
        ids=z['model_id'];xyz=z['raw_decimal'].astype(object);unit=z['raw_unit']
    with np.load(base) as z:
        np.testing.assert_array_equal(z['id'],ids);state=z['state']
    n,L=xyz.shape[:2];a,b=np.triu_indices(L,1)
    lengths=np.empty((n,len(a)),np.int32)
    for i in range(n):
        diff=xyz[i,a]-xyz[i,b]
        squared=(diff*diff).sum(axis=1)
        lengths[i]=[isqrt(int(v)*10**12)//int(unit[i]) for v in squared]
    rng=np.random.default_rng(20261207)
    slots=np.stack([np.sort(rng.permutation(L).reshape(-1,2),axis=1) for _ in range(8)])
    low,high=slots[:,:,0],slots[:,:,1]
    match=np.ascontiguousarray(low*(2*L-low-1)//2+high-low-1,dtype=np.int32)
    lib=ctypes.CDLL(str(library.resolve())).md_fractional_verify
    p32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    p8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    p64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    lib.argtypes=[p32,ctypes.c_int,p32,p8,p64];lib.restype=ctypes.c_int
    stage=np.empty(n*(n-1)//2,dtype=np.uint8);counts=np.zeros(6,dtype=np.int64)
    before=process_time()
    if lib(lengths,n,match,stage,counts)!=0:raise ArithmeticError('Independent integer kernel rejected its input')
    if not np.array_equal(np.bincount(stage,minlength=6),counts):raise ArithmeticError('Incomplete stage tally')
    if np.any((stage>0)&(state==1)):raise ArithmeticError('Independent negative conflicts with a known feasible pose')
    with MANIFEST.open() as f:sample={int(r['cache_index']) for r in csv.DictReader(f)}
    first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
    missing=np.flatnonzero((stage==0)&(state==-1))
    i=np.searchsorted(first,missing,side='right')-1;j=i+1+missing-first[i]
    outside=[(aa,bb) for aa,bb in zip(i,j) if aa not in sample or bb not in sample]
    unresolved=np.flatnonzero(stage==0).astype(np.int32)
    np.savez_compressed(out/'fractional_source_replay.npz',retained_flat=unresolved)
    with gzip.open(out/'fractional_source_replay_exceptions.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('flat','archive_i','archive_j','in_completed_1000_sample'))
        w.writerows((h,ids[aa],ids[bb],int(aa in sample and bb in sample)) for h,aa,bb in zip(missing,i,j))
    meta=dict(pairs=len(stage),all_source_negatives=int((stage>0).sum()),original_post_sample_negatives=int((state==-1).sum()),
              original_post_sample_negatives_supported=int(((stage>0)&(state==-1)).sum()),
              exceptions_with_prior_sample_rigid_or_other_proof=len(missing)-len(outside),outside_sample_exceptions=len(outside),
              additional_exclusions_among_original_open=int(((stage>0)&(state==0)).sum()),
              retained=len(unresolved),stage_counts=counts.tolist(),all_known_positive_controls=int((state==1).sum()),
              retained_sha256=hashlib.sha256(unresolved.tobytes()).hexdigest(),source_lengths_sha256=hashlib.sha256(lengths.tobytes()).hexdigest(),
              distances_setup_cpu_s=before-clock,passed_or_rejected_cpu_s=process_time()-before,wall_s=perf_counter()-wall)
    (out/'fractional_source_replay.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)
    if outside:raise ArithmeticError('An original full-pool exclusion requires further independent investigation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','base','library','output'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.source,a.base,a.library,a.output)
