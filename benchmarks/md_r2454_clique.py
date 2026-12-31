"""Certify the largest accepted clique using cuts in the graph of possible edges."""
import argparse
import csv
import gzip
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_r2454_results import maximal_cliques
from benchmarks.md_top_pairs import box_test


def fixed_size_cliques(x,y,mask,size):
    # Each clique is visited in increasing vertex order, independently of the
    # maximal-clique routine used to choose the cuts.
    ahead={}
    for a,b in zip(x[mask].tolist(),y[mask].tolist()):
        ahead.setdefault(a,set()).add(b)
    result=set()
    def extend(chosen,candidates):
        if len(chosen)==size:
            result.add(tuple(chosen))
            return
        if len(chosen)+len(candidates)<size:
            return
        for v in sorted(candidates):
            extend(chosen+[v],candidates & ahead.get(v,set()))
    extend([],set(x[mask])|set(y[mask]))
    return result


def run(labels,source_grid,poses,lib,destination,details):
    with np.load(labels) as z:
        states=z['R2454'].copy()
    with np.load(source_grid) as z:
        grid=np.ascontiguousarray(z['grid'],dtype=np.int64)
        units=int(z['units'])
        ids=z['model_id']
    with gzip.open(poses,'rt') as f:
        attainable={(int(r['i']),int(r['j'])):float(r['feasible_float']) for r in csv.DictReader(f)}
    x,y=np.triu_indices(len(grid),1)
    position={p:i for i,p in enumerate(zip(x.tolist(),y.tolist())) if states[i]==0}
    proven=maximal_cliques(x,y,states==1)
    largest=len(proven[0])
    uncovered=[g for g in maximal_cliques(x,y,states>=0) if len(g)>largest]
    # Breaking each (largest+1)-clique suffices, even if several share an edge.
    blocks={tuple(k) for g in uncovered for k in combinations(g,largest+1)}
    if blocks!=fixed_size_cliques(x,y,states>=0,largest+1):
        raise ArithmeticError('Independent five-clique enumeration disagrees')
    original=sorted(blocks)
    fn=box_test(lib)
    used=set()
    cuts={}
    with destination.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('i','j','archive_i','archive_j','rejected','units_per_A','node_cap','depth',
                    'rotations','translations','seconds'))
        while blocks:
            counts={}
            for block in blocks:
                for pair in combinations(block,2):
                    if pair in position and pair not in used:
                        counts[pair]=counts.get(pair,0)+1
            if not counts:
                break
            pair=min(counts,key=lambda p:(-counts[p],attainable[p],p))
            i,j=pair
            used.add(pair)
            stats=np.zeros(4,dtype=np.int64)
            tick=perf_counter()
            verdict=fn(grid[i],grid[j],22,3*units//5,200000,14,stats,4,5,1)
            if verdict not in (0,1):
                raise ArithmeticError('Invalid cover result')
            w.writerow((i,j,ids[i],ids[j],verdict,units,200000,14,*stats[:2],perf_counter()-tick))
            f.flush()
            if verdict:
                states[position[pair]]=-1
                for block in list(blocks):
                    if i in block and j in block:
                        cuts[block]=pair
                        blocks.remove(block)
    with details.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('possible_local_clique','contradictory_edge','contradictory_archive_edge'))
        for block in original:
            edge=cuts.get(block,())
            w.writerow((' '.join(map(str,block)),' '.join(map(str,edge)),' '.join(str(ids[a]) for a in edge)))
    if fixed_size_cliques(x,y,states>=0,largest+1)!=blocks:
        raise ArithmeticError('Cut coverage disagrees with independent enumeration')
    possible=maximal_cliques(x,y,states>=0)
    print('Largest clique lower/upper:',largest,len(possible[0]))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('labels','grid','poses','library','destination','details'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    run(a.labels,a.grid,a.poses,a.library,a.destination,a.details)
