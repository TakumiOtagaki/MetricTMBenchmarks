"""Search certified or possible R2454 cliques, preserving both sides of a finite search."""
import argparse
import csv
import ctypes
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_r2454_full_graph import edge_arrays


def solve(n,i,j,library,nodes=100000,desired=0):
    lib=ctypes.CDLL(str(library.resolve())).md_clique
    p32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    p64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    lib.argtypes=[ctypes.c_int,ctypes.c_int,p32,p32,ctypes.c_int,ctypes.c_int64,p32,p64]
    lib.restype=ctypes.c_int64
    output=np.empty(n,dtype=np.int32)
    stats=np.zeros(4,dtype=np.int64)
    status=lib(n,len(i),np.ascontiguousarray(i,dtype=np.int32),np.ascontiguousarray(j,dtype=np.int32),
               desired,nodes,output,stats)
    if status:raise ArithmeticError(f'Clique search error {status}')
    return tuple(map(int,stats)),sorted(map(int,output[:stats[0]]))


def check_small(library):
    import itertools
    rng=np.random.default_rng(20261206)
    for n in range(2,13):
        i,j=np.triu_indices(n,1)
        for prob in (0.,.25,.5,.8,1.):
            i0,j0=i[:],j[:]
            valid=rng.random(len(i0))<prob
            i0,j0=i0[valid],j0[valid]
            edges=set(zip(i0,j0))
            maximum=max(len(group) for k in range(1,n+1) for group in itertools.combinations(range(n),k)
                        if all(pair in edges for pair in itertools.combinations(group,2)))
            for nodes in (1,10,100000):
                result,group=solve(n,i0,j0,library,nodes)
                if not result[0]<=maximum<=result[1] or len(group)!=result[0] or (
                    nodes==100000 and not result[0]==maximum==result[1]) or not all(
                        e in edges for e in itertools.combinations(group,2)):
                    raise ArithmeticError(f'Clique bound mismatch on {n} random nodes, {prob} edges')
    print('55 small graphs checked against complete enumeration, including interrupted bounds')


def reload_graph(labels,kind,paths):
    ids,i,j,state=edge_arrays(labels,kind)
    extra={}
    by_id={int(n):k for k,n in enumerate(ids)}
    for path in paths:
        opener=gzip.open if path.name.endswith('.gz') else open
        with opener(path,'rt') as f:
            for r in csv.DictReader(f):
                a,b=sorted((by_id[int(r['archive_i'])],by_id[int(r['archive_j'])]))
                if a==b:raise ValueError('Self-edge')
                if 'certified' in r:value=int(r['certified'])
                else:value=-int(r['rejected'])
                if value==0:continue
                key=a*len(ids)+b
                if key in extra and extra[key]!=value:raise ArithmeticError('Contradictory extra certificates')
                extra[key]=value
    if extra:
        keys=i*len(ids)+j
        neg=np.isin(keys,np.array([k for k,v in extra.items() if v==-1],dtype=np.int64))
        if (state[neg]!=0).any():raise ArithmeticError('Negative contradicts a certified positive')
        i,j,state=i[~neg],j[~neg],state[~neg]
        if kind=='positive':
            key=np.array([k for k,v in extra.items() if v==1],dtype=np.int64)
            new=key[~np.isin(key,i*len(ids)+j)]
            i=np.r_[i,new//len(ids)];j=np.r_[j,new%len(ids)]
            state=np.ones(len(i),dtype=np.int8)
        else:
            key=np.array([k for k,v in extra.items() if v==1],dtype=np.int64)
            if not np.isin(key,i*len(ids)+j).all():raise ArithmeticError('New positive contradicted by upper graph')
            state[np.isin(i*len(ids)+j,key)]=1
    return ids,i,j,state


def run(labels,library,stem,kind,nodes,desired,extra):
    tick=perf_counter()
    ids,i,j,state=reload_graph(labels,kind,extra)
    stats,found=solve(len(ids),i,j,library,nodes,desired)
    a,b=np.triu_indices(len(found),1)
    c=np.asarray(found)
    flat=i*len(ids)+j
    key=c[a]*len(ids)+c[b]
    order=np.argsort(flat)
    selected=order[np.searchsorted(flat[order],key)]
    if not np.array_equal(flat[selected],key):raise ArithmeticError('Returned graph clique contains absent edges')
    with stem.with_suffix('.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('i','j','archive_i','archive_j','certified'))
        for k,s in enumerate(selected):
            w.writerow((c[a[k]],c[b[k]],ids[c[a[k]]],ids[c[b[k]]],int(state[s])))
    meta=dict(graph=kind,edges=len(i),attained=stats[0],rigorous_graph_upper=stats[1],
              nodes=stats[2],root_coloring_upper=stats[3],node_limit=nodes,members=ids[c].tolist(),
              open_inside=int(np.count_nonzero(state[selected]==0)),total_seconds=perf_counter()-tick)
    stem.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('check');c.add_argument('library',type=Path)
    c=sub.add_parser('find')
    for name in ('labels','library','stem'):c.add_argument(name,type=Path)
    c.add_argument('--kind',choices=('positive','possible'),default='positive')
    c.add_argument('--nodes',type=int,default=100000)
    c.add_argument('--desired',type=int,default=0)
    c.add_argument('--extra',nargs='*',type=Path,default=[])
    a=p.parse_args()
    if a.cmd=='check':check_small(a.library)
    else:run(a.labels,a.library,a.stem,a.kind,a.nodes,a.desired,a.extra)
