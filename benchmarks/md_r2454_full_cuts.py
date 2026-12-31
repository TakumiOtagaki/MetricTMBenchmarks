"""Bound the global R2454 clique size by testing open edges that occur in large candidate cliques."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_r2454_adaptive_edges import Certifier,HEADER
from benchmarks.md_r2454_full_clique import solve
from benchmarks.md_r2454_full_graph import edge_arrays


def run(folder,source,clique_lib,rigid_lib,minutes,rounds,nodes,per_round,base=None):
    start=perf_counter()
    ids,i,j,state=edge_arrays(base or folder/'full_labels.npz','possible')
    n=len(ids);by_id={int(x):k for k,x in enumerate(ids)}
    keys=i*n+j; order=np.argsort(keys)
    keys=keys[order];i=i[order];j=j[order];state=state[order]
    engine=Certifier(source,rigid_lib)
    np.testing.assert_array_equal(ids,engine.ids)
    path=folder/'adaptive_cuts.csv'
    path_rounds=folder/'adaptive_rounds.csv'
    attempts={}
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                a,b=sorted((by_id[int(r['archive_i'])],by_id[int(r['archive_j'])]))
                h=np.searchsorted(keys,a*n+b)
                new=int(r['certified'])
                if h>=len(keys) or keys[h]!=a*n+b:
                    if new>0:raise ArithmeticError('A saved acceptance contradicts the new graph')
                    continue
                prev=state[h]
                if prev!=0 and new!=prev:raise ArithmeticError('Contradictory adaptive decisions')
                state[h]=new;attempts[h]=int(r['node_limit'])
    begin_round=0
    if path_rounds.exists():
        with path_rounds.open() as f:begin_round=max([int(r['round']) for r in csv.DictReader(f)]+[0])
    previous=None
    with path.open('a') as f,path_rounds.open('a') as report:
        ew=csv.writer(f,lineterminator='\n');rw=csv.writer(report,lineterminator='\n')
        if f.tell()==0:ew.writerow(HEADER)
        if report.tell()==0:
            rw.writerow('round confirmed_clique_size confirmed_graph_upper possible_clique_found rigorous_upper graph_nodes candidate_open edges_tested resolved_rejections resolved_acceptances remaining_unknown elapsed_s positive_clique_members possible_clique_members'.split())
        for step in range(begin_round+1,begin_round+rounds+1):
            p=state==1
            pos,known=solve(n,i[p],j[p],clique_lib,50000)
            retain=state>=0
            upper,proposed=solve(n,i[retain],j[retain],clique_lib,nodes)
            found=np.asarray(proposed)
            a,b=np.triu_indices(len(found),1)
            positions=np.searchsorted(keys,found[a]*n+found[b])
            unresolved=positions[state[positions]==0]
            if not unresolved.size and len(proposed)>len(known):
                # This graph search has supplied a better all-positive incumbent.
                known=proposed
            if upper[1]<=len(known):
                rw.writerow((step,len(known),max(pos[1],len(known)),upper[0],upper[1],upper[2],len(unresolved),
                             0,0,0,int((state==0).sum()),perf_counter()-start,
                             ' '.join(map(str,ids[known])),' '.join(map(str,ids[proposed]))))
                report.flush();break
            if not len(unresolved) or (previous is not None and np.array_equal(previous,unresolved)):
                # Search for any strictly larger candidate instead of revisiting an unchanged clique.
                take,proposed=solve(n,i[retain],j[retain],clique_lib,max(200000,nodes),len(known)+1)
                if take[1]<=len(known):
                    upper=take;unresolved=np.empty(0,dtype=int)
                else:
                    found=np.asarray(proposed);a,b=np.triu_indices(len(found),1)
                    positions=np.searchsorted(keys,found[a]*n+found[b])
                    unresolved=positions[state[positions]==0]
            previous=unresolved.copy()
            trials=neg=ok=0
            # Diagnose the entire returned clique where the time budget permits;
            # lower-degree vertices are visited last if a round is truncated.
            deg=np.bincount(np.r_[i[retain],j[retain]],minlength=n)
            priority=np.argsort(-(deg[i[unresolved]]+deg[j[unresolved]]),kind='stable')
            for h in unresolved[priority[:per_round]]:
                if perf_counter()-start>minutes*60:break
                cap=10000 if h not in attempts else min(2000000,attempts[h]*8)
                a_id,b_id=map(int,(ids[i[h]],ids[j[h]]))
                # A positive from any fit is checked exactly. Spend on multi-start only
                # when a one-start, high-budget negative check itself cannot decide.
                result=engine.one(a_id,b_id,cap,23,False)
                if result[0]==0:result=engine.one(a_id,b_id,cap,25,True);depth=25
                else:depth=23
                ew.writerow((a_id,b_id,*result,cap,depth));f.flush()
                state[h]=result[0];attempts[h]=cap
                neg+=int(result[0]==-1);ok+=int(result[0]==1);trials+=1
            rec=(step,len(known),max(pos[1],len(known)),upper[0],upper[1],upper[2],len(unresolved),
                 trials,neg,ok,int((state==0).sum()),perf_counter()-start,
                 ' '.join(map(str,ids[known])),' '.join(map(str,ids[proposed])))
            rw.writerow(rec);report.flush()
            print('round, lower, graph incumbent/upper, unknown in clique, tested, neg, pos, seconds:',
                  step,len(known),upper[0],upper[1],len(unresolved),trials,neg,ok,int(perf_counter()-start),flush=True)
            if not trials or perf_counter()-start>minutes*60:break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('folder','source','clique_lib','rigid_lib'):p.add_argument(n,type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--minutes',type=float,default=20)
    p.add_argument('--rounds',type=int,default=300)
    p.add_argument('--nodes',type=int,default=10000)
    p.add_argument('--per-round',type=int,default=500)
    a=p.parse_args()
    run(a.folder,a.source,a.clique_lib,a.rigid_lib,a.minutes,a.rounds,a.nodes,a.per_round,a.base)
