"""Verify the selected CASP upper-bound witnesses on the archived CIF/PDB decimals."""
import argparse
import csv
import gzip
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.fractional_audit import GRID, replay, scale_upper, rounded_coordinate
from benchmarks.fractional_pilot import DEST


def protein_scale_upper(n):
    # Smallest integer upper bound for grid*(1.24*cuberoot(n-15)-1.8).
    lo,hi=0,10*GRID
    limit=(124*GRID)**3*(n-15)
    while (100*hi+180*GRID)**3<limit:
        hi*=2
    while lo+1<hi:
        mid=(lo+hi)//2
        if (100*mid+180*GRID)**3 < limit:
            lo=mid
        else:
            hi=mid
    return max(GRID//2,hi)


def grid_lengths(dec):
    coords=np.array([[rounded_coordinate(v,GRID) for v in line] for line in dec],dtype=np.int64)
    if np.max(abs(coords))>=500*GRID:
        raise ValueError('coordinates too large for int64 squared sum')
    g=coords[:,None,:]-coords[None,:,:]
    squared=np.sum(g*g,axis=-1)
    i,j=np.triu_indices(len(coords),1)
    data=np.zeros((len(coords),len(coords)),dtype=np.int64)
    data[i,j]=[isqrt(int(v)) for v in squared[i,j]]
    return data


def run(tag,archive,cache,dest):
    from benchmarks.fractional_source_grids import ARCHIVE_SHA,archived_decimals
    with (dest/(tag+'_roster.csv')).open() as f:
        roster={r['archive_identifier']:(int(r['local_index']),int(r['cache_index'])) for r in csv.DictReader(f)}
    with gzip.open(dest/(tag+'_witnesses.csv.gz'),'rt') as f:
        witnesses=list(csv.DictReader(f))
    needed={int(r[k]) for r in witnesses for k in ('i','j')}
    with np.load(cache) as a:
        coords=a['coords']
    L=coords.shape[1]
    d=protein_scale_upper(L) if tag=='T1284' else scale_upper(L)
    lengths={}
    wanted = {k for k,(ix,_) in roster.items() if ix in needed}
    for key, dec in archived_decimals(tag,archive,wanted):
        ix,k = roster[key]
        if ix in lengths:
            raise ValueError('duplicate original model')
        np.testing.assert_array_equal(np.asarray(dec,dtype=float),coords[k])
        lengths[ix] = grid_lengths(dec)
    if set(lengths)!=needed:
        raise ValueError('missing witness coordinates')
    with gzip.open(dest/(tag+'_replay.csv.gz'),'wt') as f:
        wr=csv.writer(f)
        wr.writerow('i j method upper_numerator upper_denominator strictly_below_4_over_5'.split())
        for r in witnesses:
            i,j=int(r['i']),int(r['j'])
            a,b=replay(r['residue_i-residue_j-numerator'],lengths[i],lengths[j],L,d)
            strict=5*a<4*b
            if a/b+1e-12<float(r['upper']):
                raise ValueError('replay inconsistency')
            wr.writerow([i,j,r['method'],a,b,int(strict)])
    print(tag,len(witnesses),len(needed),ARCHIVE_SHA[tag],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['R2454','T1284'])
    p.add_argument('archive',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    run(args.tag,args.archive,args.cache,args.output)
