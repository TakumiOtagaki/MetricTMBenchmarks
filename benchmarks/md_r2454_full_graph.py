"""Source-certified threshold graphs for all 9,045 R2454 models, and clique search."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_source_grids import archived_decimals,grids,ARCHIVE_SHA
from benchmarks.md_r2454_results import MANIFEST


def prepare(cache,archive,dest):
    with np.load(cache) as z:
        ids=z['model_id'].copy()
        coords=z['coords'].copy()
    if len(set(map(int,ids)))!=9045 or coords.shape!=(9045,22,3):
        raise ValueError('Need every eligible model of R2454')
    positions={str(int(a)):k for k,a in enumerate(ids)}
    coarse=np.empty(coords.shape,dtype=np.int64)
    fine=np.empty_like(coarse)
    raw=np.empty_like(coarse)
    raw_unit=np.empty(len(ids),dtype=np.int64)
    seen=set()
    for name,decimal in archived_decimals('R2454',archive,set(positions)):
        if name in seen:raise ValueError('Duplicate model')
        seen.add(name)
        k=positions[name]
        np.testing.assert_array_equal(coords[k],np.array(decimal,dtype=float))
        coarse[k],fine[k]=grids(decimal)
        values=[[Decimal(v) for v in p] for p in decimal]
        unit=10**max(0,max(-v.as_tuple().exponent for p in values for v in p))
        if unit>10**15:raise ValueError('Source decimals exceed the audited int64 range')
        raw_unit[k]=unit
        for a,row in enumerate(values):
            for b,value in enumerate(row):
                num,den=value.as_integer_ratio()
                if unit%den:raise ArithmeticError('Inexact original decimal grid')
                raw[k,a,b]=num*(unit//den)
    if seen!=set(positions):raise ValueError('Missing source models')
    np.savez_compressed(dest,model_id=ids,coarse=coarse,fine=fine,raw_decimal=raw,raw_unit=raw_unit,source_sha256=ARCHIVE_SHA['R2454'])


def classify(cache,grid,dest):
    from benchmarks.fractional_certified import classify as cascade
    from benchmarks.fractional_inline import PoseChecks
    from benchmarks.test_split import SEED
    start=perf_counter()
    with np.load(cache) as z,np.load(grid) as g:
        ids=z['model_id'].copy()
        coords=z['coords'].astype(float)
        np.testing.assert_array_equal(ids,g['model_id'])
        if str(g['source_sha256'])!=ARCHIVE_SHA['R2454']:raise ValueError('Wrong original archive')
        coarse,fine=g['coarse'],g['fine']
    n=len(ids)
    if n!=9045:raise ValueError('Incomplete model pool')
    states,stats=cascade(coords,coarse,SEED,False,'cascade',8,PoseChecks(fine))
    if states.shape!=(n*(n-1)//2,):raise ArithmeticError('Incomplete graph')
    with MANIFEST.open() as f:
        sample=np.array([int(r['cache_index']) for r in csv.DictReader(f)])
    a,b=np.triu_indices(len(sample),1);i,j=sample[a],sample[b]
    index=n*i-i*(i+1)//2+j-i-1
    with np.load(Path('reports/followup/md/R2454/certified_labels.npz')) as z:
        truth=z['R2454']
    if np.any((states[index]!=0)&(states[index]!=truth)):
        raise ArithmeticError('Whole-archive decisions contradict a proven sample label')
    sample_rescued=int((states[index]==0).sum())
    initial_counts=np.bincount(states+1,minlength=3).tolist()
    states[index]=truth
    np.savez_compressed(dest/'full_labels.npz',id=ids,state=states)
    counts=np.bincount(states+1,minlength=3).tolist()
    meta=dict(models=n,pairs=len(states),archive_sha256=ARCHIVE_SHA['R2454'],
              initial_certified_neg_open_pos=initial_counts,sample_unknowns_resolved=sample_rescued,
              certified_negative=counts[0],open=counts[1],certified_positive=counts[2],
              final_sha256=hashlib.sha256(states.tobytes()).hexdigest(),cascade_seconds=stats[0],
              source_cache_load_and_output_seconds=perf_counter()-start-stats[0],
              feature_seconds=stats[1],kabsch_pairs=stats[2],reweight_pairs=stats[3])
    (dest/'full_labels.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


def edge_arrays(path,kind):
    with np.load(path) as z:ids=z['id'];state=z['state']
    n=len(ids)
    # Invert the np.triu_indices row order only for stored links.
    flat=np.flatnonzero(state>=0 if kind=='possible' else state==1)
    start=np.arange(n,dtype=np.int64)
    start=n*start-start*(start+1)//2
    i=np.searchsorted(start,flat,side='right')-1
    j=i+1+(flat-start[i])
    if np.any(i>=j) or np.any(j>=n):raise ArithmeticError('Invalid upper triangle index')
    return ids,i,j,state[flat]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('prepare')
    for k in ('cache','archive','dest'):q.add_argument(k,type=Path)
    q=sub.add_parser('classify')
    for k in ('cache','grid','dest'):q.add_argument(k,type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.cache,a.archive,a.dest)
    else:classify(a.cache,a.grid,a.dest)
