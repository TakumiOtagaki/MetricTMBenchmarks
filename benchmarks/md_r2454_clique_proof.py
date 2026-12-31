"""Produce or replay an explicit exclusion for every possible eight-model set in a frozen graph."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np

from benchmarks.md_r2454_full_graph import edge_arrays
from benchmarks.md_r2454_hitting import enumerate_k,greedy,index


def run(folder,library,cuts,k):
    file=folder/'before_k8.npz'
    ids,i,j,_=edge_arrays(file,'possible')
    with np.load(file) as z:state=z['state'].copy()
    n=len(ids);lookup={int(name):k for k,name in enumerate(ids)}
    records={}
    for path in cuts:
        with path.open() as f:
            for r in csv.DictReader(f):
                a,b=sorted((lookup[int(r['archive_i'])],lookup[int(r['archive_j'])]))
                val=int(r['certified']);h=index(n,a,b)
                if val:
                    if state[h] and state[h]!=val:raise ArithmeticError('Conflicting group evidence')
                    state[h]=val
                    if val==-1:records[h]=(int(ids[a]),int(ids[b]),path.name)
    cl=enumerate_k(n,i,j,library,k,100000)
    if len(cl)==100000:raise ArithmeticError('Candidate enumeration truncated')
    a,b=np.triu_indices(k,1)
    pairs=index(n,cl[:,a].astype(np.int64),cl[:,b].astype(np.int64))
    done=np.any(state[pairs]==-1,axis=1)
    choices,known=greedy(cl[~done],n,state,2000) if not done.all() else ([],None)
    if known is not None:raise ArithmeticError('A group is verified positive and cannot be excluded')
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    with (folder/f'k{k}_needed.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('archive_i','archive_j'))
        for h in choices:
            x=np.searchsorted(starts,h,side='right')-1;y=x+1+h-starts[x];w.writerow((ids[x],ids[y]))
    with gzip.open(folder/f'k{k}_candidates.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('members','excluded_i','excluded_j','proof'))
        for row,edges,solved in zip(cl,pairs,done):
            cert=next((records[e] for e in edges if e in records),('','',''))
            if bool(cert[0])!=solved:raise ArithmeticError('Unexplained excluded group')
            w.writerow((' '.join(map(str,ids[row])),*cert))
    print(f'Possible {k}-cliques, blocked, unblocked, proposed further edges:',
          len(cl),int(done.sum()),int((~done).sum()),len(choices),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('library',type=Path)
    p.add_argument('--cuts',nargs='*',type=Path,default=[]);p.add_argument('--size',type=int,default=8)
    a=p.parse_args();run(a.folder,a.library,a.cuts,a.size)
