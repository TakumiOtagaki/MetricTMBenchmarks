"""Choose remaining rigid-motion tests from largest possible cliques at given cutoffs."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.consensus_bounds import maximum_clique
from benchmarks.external_protein_graph import CUTS,PairCover
from benchmarks.protein_replication_summary import rational

def search(source,dest,lib,target,cut,max_queries,nodes):
    if (dest/'closed_sweeps.txt').exists():
        raise SystemExit('This output directory is closed to new sweeps. Use a new output directory.')
    path=dest/(target+'_predictions');z=np.load(source/(path.name+'.npz'))
    classes=z['geometry_class'];reps=np.unique(classes,return_index=True)[1];n=len(reps)
    idx={k:i for i,k in enumerate(reps)}
    with gzip.open(path.with_suffix('.states.csv.gz'),'rt') as f:
        states=np.full((n,n),'R')
        for r in csv.DictReader(f):
            i,j=[idx[int(r[a])] for a in ('i','j')]
            states[i,j]=states[j,i]=r['states_70_75_80_85_90_95'][CUTS.index(cut)]
    with gzip.open(path.with_suffix('.brackets.csv.gz'),'rt') as f:
        low=np.zeros((n,n))
        for r in csv.DictReader(f):
            i,j=[idx[int(r[a])] for a in ('i','j')];low[i,j]=low[j,i]=float(rational(r,'lower'))
    # Read finished additional cuts that may post-date the state snapshot.
    for p in sorted(path.parent.glob(path.name+'.p*.csv.gz.time')):
        with gzip.open(str(p)[:-5],'rt') as f:
            for r in csv.DictReader(f):
                if int(r['excluded']) and int(r['cutoff_ticks'])<cut*10000:
                    i,j=[idx[int(r[a])] for a in ('i','j')]
                    if states[i,j]=='A':raise ValueError('negative conflicts with feasible pose')
                    states[i,j]=states[j,i]='R'
    solver=PairCover(z,lib);seen=set();total=0;start=perf_counter()
    file=path.with_suffix(f'.pc{cut}.csv.gz')
    def clique(mask,expanded):
        m=mask.copy();np.fill_diagonal(m,True)
        if expanded:m=m[classes[:,None],classes[None,:]]
        np.fill_diagonal(m,False)
        graph=[sum(1<<int(k) for k in np.flatnonzero(row)) for row in m]
        ids=maximum_clique(graph)
        return [int(classes[i]) if expanded else i for i in ids]
    with gzip.open(file,'xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('i j cutoff_ticks excluded rotations translations depth seconds work_limit translation_depth'.split())
        lower=[len(clique(states=='A',e)) for e in (False,True)]
        upper=[n,len(classes)]
        for expanded in (False,True):
            while True:
                group=clique(states!='R',expanded);upper[expanded]=len(group)
                if len(group)<=lower[expanded] or total>=max_queries:break
                options={tuple(sorted((a,b))) for a in group for b in group if a!=b and states[a,b]=='U'}-seen
                if not options:break
                a,b=min(options,key=lambda pair:(low[pair],pair));seen.add((a,b));tick=perf_counter()
                flag,st=solver.query(solver.prepare(reps[a],reps[b]),Fraction(cut*10000-1,1000000),nodes,22)
                if flag:states[a,b]=states[b,a]='R'
                total+=1;w.writerow([reps[a],reps[b],cut*10000-1,flag,*st[[0,1,3]],perf_counter()-tick,nodes,22]);f.flush()
    with Path(str(file)+'.time').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['wall_seconds','queries','distinct_lower','distinct_upper','all_files_lower','all_files_upper'])
        w.writerow([perf_counter()-start,total,lower[0],upper[0],lower[1],upper[1]])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('dest',type=Path);p.add_argument('library',type=Path)
    p.add_argument('--target');p.add_argument('--cutoff',type=int,choices=CUTS);p.add_argument('--limit',type=int,default=1200)
    p.add_argument('--nodes',type=int,default=12000);a=p.parse_args();search(a.cache,a.dest,a.library,a.target,a.cutoff,a.limit,a.nodes)
