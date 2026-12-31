"""Exhaustive GCAA arrivals with the eight-residue integer scan and per-query IDs."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.md_compiled_queries import kernel
from benchmarks.md_exact_residual import COARSE, distance_grids
from benchmarks.md_fixed_queries import encode
from benchmarks.online_index import upper
from benchmarks.test_split import SEED, sites


def arrivals(source,library,reference,output):
    with np.load(source) as z:
        raw=z['coords'].astype(float)
    if raw.shape!=(28560,8,3):
        raise ValueError('Expected complete GCAA archive')
    with reference.open() as f:
        expected=next(r['sha256'] for r in csv.DictReader(f)
                      if r['mode']=='scan' and float(r['tau'])==.8)
    prep=perf_counter()
    rng=np.random.default_rng(SEED)
    match=np.stack([rng.permutation(8).reshape(4,2) for _ in range(8)])
    poses,full=encode(raw,raw[0],match)
    float_s=perf_counter()-prep
    prep=perf_counter()
    graph=EdgeSet(8,full_edges(8))
    _,dist=distance_grids(raw,graph.edges)
    fixed=np.ascontiguousarray(dist[:,graph.lookup[match[:,:,0],match[:,:,1]]],dtype=np.uint32)
    grid_s=perf_counter()-prep
    prep=perf_counter()
    # Cover all unsigned 16-bit lengths before seeing any query. For a longer
    # trace the lookup would need to grow; the eight-residue archive fits.
    length_limit=np.iinfo(np.uint16).max
    if fixed.max()>length_limit:
        raise ValueError('Source exceeds the configured 65.535 Å length limit')
    fn,table=kernel(library,int(length_limit))
    ids=np.empty(len(raw),dtype=np.uint32)
    setup_s=perf_counter()-prep
    with output.open('w') as f:
        writer=None
        for rep in range(3):
            found=[]
            opened=[]
            checked=0
            start=perf_counter()
            for j in range(len(raw)):
                n=fn(fixed,table,j,8*COARSE//5,ids)
                candidates=ids[:n]
                if n:
                    score=sites(poses[candidates],poses[j],.3).mean(axis=1)
                    yes=candidates[score>=.8]
                    other=candidates[score<.8]
                    pending=other[upper(np.abs(full[other]-full[j]),.3,8)>=.8]
                else:
                    yes=pending=ids[:0]
                found.append(yes)
                opened.append(pending)
                checked+=n
            warm=perf_counter()-start
            digest=hashlib.sha256()
            for pairs in zip(found,opened):
                for group in pairs:
                    digest.update(np.asarray([len(group)],dtype='<i8').tobytes())
                    digest.update(group.astype('<i8').tobytes())
            if digest.hexdigest()!=expected:
                raise ArithmeticError('Individual accepted or deferred IDs differ from exhaustive scan')
            row=dict(frames=len(raw),pairs=len(raw)*(len(raw)-1)//2,tau=.8,rep=rep,
                     float_encoding_s=float_s,integer_encoding_s=grid_s,setup_s=setup_s,
                     warm_s=warm,total_s=warm+float_s+grid_s+setup_s,
                     integer_survivors=checked,accepted=sum(map(len,found)),unresolved=sum(map(len,opened)),
                     sha256=digest.hexdigest())
            if writer is None:
                writer=csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('source','library','reference','output'):
        a.add_argument(name,type=Path)
    args=a.parse_args()
    arrivals(args.source,args.library,args.reference,args.output)
