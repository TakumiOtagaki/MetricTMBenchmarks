"""Certify the global clique number by hitting enumerated possible (k+1)-cliques."""
import argparse
import csv
import ctypes
import heapq
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_r2454_adaptive_edges import Certifier,HEADER
from benchmarks.md_r2454_full_clique import solve


def enumerate_k(n,i,j,lib,k,cap):
    fn=ctypes.CDLL(str(lib.resolve())).md_k_cliques
    p=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,ctypes.c_int,p,p,ctypes.c_int,ctypes.c_int,p]
    fn.restype=ctypes.c_int
    cl=np.empty((cap,k),dtype=np.int32)
    got=fn(n,len(i),np.ascontiguousarray(i,dtype=np.int32),np.ascontiguousarray(j,dtype=np.int32),k,cap,cl)
    if got<0:raise ArithmeticError('Invalid clique enumeration graph')
    return np.sort(cl[:got],axis=1)


def validate(lib):
    rng=np.random.default_rng(20261206)
    for n in range(3,13):
        x,y=np.triu_indices(n,1)
        for p in (0,.3,.7,1):
            selected=rng.random(len(x))<p
            i,j=x[selected],y[selected]
            support=set(zip(i,j))
            for k in range(2,min(n,6)+1):
                truth={c for c in combinations(range(n),k) if all(e in support for e in combinations(c,2))}
                found=enumerate_k(n,i,j,lib,k,10000)
                if len(found)!=len(truth) or set(map(tuple,found))!=truth:
                    raise ArithmeticError('k-clique enumeration disagrees with exhaustive subsets')
    print('Clique enumeration verified against every subset on 40 small graphs')


def index(n,i,j):
    return n*i-i*(i+1)//2+j-i-1


def greedy(cl,n,state,limit):
    from collections import defaultdict
    a,b=np.triu_indices(cl.shape[1],1)
    pairs=index(n,cl[:,a].astype(np.int64),cl[:,b].astype(np.int64))
    values=state[pairs]
    if np.any(values==-1):raise ArithmeticError('Enumeration contains excluded edge')
    positive=np.where(np.all(values==1,axis=1))[0]
    if len(positive):return [],cl[positive[0]]
    candidate_sets=[row[v==0].tolist() for row,v in zip(pairs,values)]
    by_edge=defaultdict(list)
    for c,group in enumerate(candidate_sets):
        for h in group:by_edge[h].append(c)
    count={h:len(m) for h,m in by_edge.items()}
    heap=[(-v,k) for k,v in count.items()];heapq.heapify(heap)
    covered=np.zeros(len(cl),dtype=bool)
    chosen=[]
    for _ in range(limit):
        while heap:
            neg,h=heapq.heappop(heap)
            if -neg==count[h]:break
        else:break
        if not count[h]:break
        chosen.append(h)
        touched=set()
        for c in by_edge[h]:
            if covered[c]:continue
            covered[c]=True
            for other in candidate_sets[c]:
                count[other]-=1;touched.add(other)
        for other in touched:
            if count[other]:heapq.heappush(heap,(-count[other],other))
    return chosen,None


def run(folder,labels,source,clique_lib,rigid_lib,minutes,cap,batch,rounds,prior):
    tick=perf_counter()
    engine=Certifier(source,rigid_lib)
    with np.load(labels) as z:
        ids=z['id'];state=z['state'].copy()
    np.testing.assert_array_equal(ids,engine.ids)
    n=len(ids);lookup=engine.by_id
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    def ends(flat):
        i=np.searchsorted(starts,flat,side='right')-1
        return i,i+1+flat-starts[i]
    path=folder/'clique_hitting_cuts.csv'
    history=folder/'clique_hitting_rounds.csv'
    attempts={}
    for p in [*prior,*([path] if path.exists() else [])]:
        with p.open() as f:
            for r in csv.DictReader(f):
                i,j=sorted((lookup[int(r['archive_i'])],lookup[int(r['archive_j'])]))
                h=index(n,i,j);v=int(r['certified'])
                if v and state[h] and v!=state[h]:raise ArithmeticError('Prior cut conflicts with labels')
                if v:state[h]=v
                attempts[h]=int(r['node_limit'])
    first=0
    if history.exists():
        with history.open() as f:first=max([int(r['round']) for r in csv.DictReader(f)]+[0])
    with path.open('a') as f,history.open('a') as g:
        w=csv.writer(f,lineterminator='\n');rw=csv.writer(g,lineterminator='\n')
        if f.tell()==0:w.writerow(HEADER)
        if g.tell()==0:rw.writerow('round lower upper desired candidate_cliques cap fully_enumerated cuts new_negative new_positive open elapsed_s lower_members'.split())
        for roundno in range(first+1,first+rounds+1):
            pos=np.flatnonzero(state==1)
            i,j=ends(pos)
            lo,known=solve(n,i,j,clique_lib,200000)
            links=np.flatnonzero(state>=0)
            i,j=ends(links)
            hi,_=solve(n,i,j,clique_lib,200000)
            desired=len(known)+1
            cl=np.empty((0,desired),dtype=int) if hi[1]<desired else enumerate_k(n,i,j,clique_lib,desired,cap)
            if not len(cl):hi=(len(known),len(known),hi[2],hi[3])
            choices=[];new_group=None
            if len(cl):
                choices,new_group=greedy(cl,n,state,batch)
                if new_group is not None:
                    raise ArithmeticError('Positive-graph clique search missed a larger group')
            nneg=npos=ntested=0
            for h in choices:
                if perf_counter()-tick>minutes*60:break
                a,b=ends(h);idx,jdx=int(ids[a]),int(ids[b])
                nc=12000 if h not in attempts else min(2000000,attempts[h]*8)
                depth=23
                result=engine.one(idx,jdx,nc,depth,False)
                if result[0]==0:
                    depth=25
                    result=engine.one(idx,jdx,nc,depth,True)
                w.writerow((idx,jdx,*result,nc,depth));f.flush()
                state[h]=result[0];attempts[h]=nc
                ntested+=1;nneg+=int(result[0]<0);npos+=int(result[0]>0)
            rec=(roundno,len(known),hi[1],desired,len(cl),cap,int(len(cl)<cap),
                 ntested,nneg,npos,int((state==0).sum()),perf_counter()-tick,' '.join(map(str,ids[known])))
            rw.writerow(rec);g.flush()
            print(rec[:12],flush=True)
            if not len(cl) or not ntested or perf_counter()-tick>minutes*60:break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('check');q.add_argument('library',type=Path)
    q=sub.add_parser('run')
    for name in ('folder','labels','source','clique_lib','rigid_lib'):q.add_argument(name,type=Path)
    q.add_argument('--minutes',type=float,default=30);q.add_argument('--cap',type=int,default=20000)
    q.add_argument('--batch',type=int,default=200);q.add_argument('--rounds',type=int,default=300)
    q.add_argument('--prior',nargs='*',type=Path,default=[])
    a=p.parse_args()
    if a.cmd=='check':validate(a.library)
    else:run(a.folder,a.labels,a.source,a.clique_lib,a.rigid_lib,a.minutes,a.cap,a.batch,a.rounds,a.prior)
