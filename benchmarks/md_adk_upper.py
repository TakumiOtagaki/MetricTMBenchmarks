"""Replay every AdK assignment on exact DCD coordinates and an enclosed protein scale."""
import argparse
import csv
import gzip
import hashlib
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.adk_threshold_graph import interval_table
from benchmarks.fractional_audit import UNIT,edge_lower
from benchmarks.fractional_quantized import GRID,UNIT as OLD_UNIT
from benchmarks.md_adk_exact import RAW_SCORES
from benchmarks.md_adk_source import DYADIC,direct_trace,scale_interval


def audit(folder,cache,output):
    started=perf_counter()
    coords,source,_=direct_trace(folder,cache)
    n,L=coords.shape[:2]
    grid=np.rint(coords*GRID).astype(np.int64)
    edges,quantized,lookup,dhi=interval_table(grid,L)
    if dhi!=scale_interval(GRID)[1]:
        raise ArithmeticError('Prior scale differs from the exact cubing test')
    precise=10**8
    dupper=scale_interval(precise)[1]
    floor_dist=np.empty((n,len(edges)),dtype=np.int64)
    a,b=edges.T
    for k in range(n):
        diff=source[k,a]-source[k,b]
        square=(diff*diff).sum(axis=1)
        floor_dist[k]=[isqrt(int(p)*precise**2)//DYADIC for p in square]
    edges_lookup=np.full((L,L),-1,dtype=int)
    edges_lookup[a,b]=edges_lookup[b,a]=np.arange(len(edges))
    w=np.zeros((L,L),dtype=np.int64)
    den=2*L*UNIT
    old_den=2*L*OLD_UNIT
    digest=hashlib.sha256()
    before=perf_counter()
    with gzip.open(RAW_SCORES,'rt') as inp,gzip.open(output/'adk_source_upper.csv.gz','wt') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(('i','j','upper_num','upper_den'))
        for row in csv.DictReader(inp):
            i,j=int(row['i']),int(row['j'])
            value=lookup[np.abs(quantized[i]-quantized[j])//8]
            w[a,b]=w[b,a]=value
            rr,cc=linear_sum_assignment(w,maximize=True)
            if not np.array_equal(rr,np.arange(L)) or not np.array_equal(np.sort(cc),rr):
                raise ArithmeticError('Invalid assignment')
            if old_den-int(w[rr,cc].sum())!=int(row['upper_num']) or old_den!=int(row['upper_den']):
                raise ArithmeticError('Published assignment optimum not reproduced')
            digest.update(np.asarray(cc,dtype='u1').tobytes())
            ix=edges_lookup[rr,cc]
            ids=ix[ix>=0]
            gaps=np.maximum(np.abs(floor_dist[i,ids]-floor_dist[j,ids])-1,0)
            short=sum(edge_lower(int(g),dupper) for g in gaps)
            upper=den-short
            if upper*old_den>int(row['upper_num'])*den:
                raise ArithmeticError('Exact-coordinate edge replay weakened the reported upper')
            writer.writerow((i,j,upper,den))
    (output/'adk_upper_replay.json').write_text(json.dumps(dict(frames=n,sites=L,pairs=n*(n-1)//2,
        original_grid=GRID,distance_units=precise,d_upper_num=dupper,d_den=precise,
        permutations_sha256=digest.hexdigest(),lengths_and_setup_s=before-started,
        assignments_and_replay_s=perf_counter()-before,total_s=perf_counter()-started),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','cache','output'):p.add_argument(k,type=Path)
    args=p.parse_args()
    audit(args.folder,args.cache,args.output)
