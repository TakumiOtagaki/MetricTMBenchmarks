"""Find largest groups containing the original quartet, including mutual edges of new members."""
import argparse
import csv
import gzip
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.fractional_matching import EdgeSet,full_edges
from benchmarks.md_r2454_extend import internal_lengths,source_grids,upper_for
from benchmarks.md_r2454_poses import search,witness
from benchmarks.md_r2454_results import maximal_cliques
from benchmarks.md_top_pairs import box_test
from benchmarks.test_split import SEED


def largest(ids,edges):
    if not ids:
        return [()]
    if not edges:
        return [(i,) for i in ids]
    x,y=np.array(edges,dtype=int).T
    groups=maximal_cliques(x,y,np.ones(len(x),dtype=bool))
    maximum=max(map(len,groups))
    return [c for c in groups if len(c)==maximum]


def assess(a,b,ids,coords,grid,fine,lengths,graph,fn,initial):
    num,den,terms=upper_for(lengths[a],lengths[b],graph)
    if 5*num<4*den:
        return 'excluded','fractional',num,den,terms
    rng=np.random.default_rng([SEED,int(ids[a]),int(ids[b])])
    _,r,t=search(coords[a],coords[b],initial,rng.choice(len(initial)-1,24,replace=False))
    low,low_den,q,tr=witness(fine[a],fine[b],r,t)
    if 5*low>=4*low_den:
        return 'qualifies','pose',low,low_den,' '.join(map(str,(*q,*tr,10**6)))
    for cap,depth,mode in [(2000,6,1),(20000,8,1),(200000,14,1),(1000000,17,3)]:
        stats=np.zeros(4,dtype=np.int64)
        verdict=fn(grid[a],grid[b],22,180000,cap,depth,stats,4,5,mode)
        if verdict not in (0,1):
            raise ArithmeticError('Invalid rigid cover')
        if verdict:
            return 'excluded','rigid','','',f'{cap} {depth} {mode} {stats[0]} {stats[1]}'
    return 'open','budget','','',f'{low} {low_den} {num} {den}'


def run(cache,archive,grid_cache,library,folder):
    with (folder/'full_pool_extensions.csv').open() as f:
        r=list(csv.DictReader(f))
    with gzip.open(folder/'full_pool_fractional.csv.gz','rt') as f:
        fractional=list(csv.DictReader(f))
    with (folder/'quartet_poses.csv').open() as f:
        quartet={int(z['archive_id']) for z in csv.DictReader(f)}
    with np.load(cache) as z:
        all_ids=set(z['model_id'].tolist())
    tested=[int(z['model']) for z in r+fractional]
    if len(tested)!=9041 or set(tested)!=all_ids-quartet or len(set(tested))!=len(tested):
        raise ArithmeticError('Quartet comparison roster is incomplete')
    yes={int(z['model']) for z in r if z['outcome']=='extends'}
    maybe=yes|{int(z['model']) for z in r if z['outcome']=='open'}
    pairs=list(combinations(sorted(maybe),2))
    if pairs:
        ids,coords,grid,fine=source_grids(cache,archive,grid_cache)
        graph=EdgeSet(22,full_edges(22))
        lengths=internal_lengths(fine,graph.edges)
        by_id={n:k for k,n in enumerate(ids)}
        fn=box_test(library)
        triple=np.array(list(combinations(range(22),3)))
        initial=np.zeros((len(triple)+1,22))
        initial[np.arange(len(triple))[:,None],triple]=1
        initial[-1]=1
    edges_yes=[]
    edges_maybe=[]
    with (folder/'full_pool_extension_edges.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('first','second','outcome','method','numerator','denominator','witness'))
        for i,j in pairs:
            state,method,num,den,record=assess(by_id[i],by_id[j],ids,coords,grid,fine,lengths,graph,fn,initial)
            w.writerow((i,j,state,method,num,den,record))
            f.flush()
            if state=='qualifies' and i in yes and j in yes:
                edges_yes.append((i,j))
            if state!='excluded':
                edges_maybe.append((i,j))
    groups_yes=largest(yes,edges_yes)
    groups_maybe=largest(maybe,edges_maybe)
    with (folder/'full_pool_anchored_groups.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('graph','size_including_four','archive_ids'))
        for label,groups in [('guaranteed',groups_yes),('possible',groups_maybe)]:
            for group in sorted(groups):
                full=sorted(quartet|set(group))
                w.writerow((label,len(full),' '.join(map(str,full))))
    print('Additional members individually guaranteed/possible:',len(yes),len(maybe))
    print('Maximum size among groups containing the quartet:',len(groups_yes[0])+4,len(groups_maybe[0])+4)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','archive','grid_cache','library','folder'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.cache,a.archive,a.grid_cache,a.library,a.folder)
