"""Certify mutually similar groups among CASP model-1 submissions before native evaluation."""
import argparse
import csv
import gzip
import hashlib
import tarfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.casp16_pose_audit import improve, official, strict_trace
from benchmarks.certificate_audit import lower_bound, scale_interval, transform
from benchmarks.consensus_bounds import graph_bounds
from benchmarks.fractional_audit import edge_lower, UNIT
from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for
from benchmarks.rigid_pilot import load_search
from benchmarks.test_split import SEED, fit, rna_scale, sites


def load_first(path):
    traces=[];skipped=[]
    with tarfile.open(path) as tar:
        for member in tar:
            name=Path(member.name).name
            if not member.isfile() or not name.endswith('_1'): continue
            raw=tar.extractfile(member).read(); sha=hashlib.sha256(raw).hexdigest()
            try: trace=strict_trace(raw)
            except ValueError as error:
                skipped.append((name,sha,str(error)));continue
            ids=tuple((i,trace[i][0]) for i in sorted(trace))
            # Original PDBs use at most 4 decimal digits; verify before forming the grid.
            pos=[[v*10000 for v in trace[i][1]] for i,_ in ids]
            if any(v.denominator!=1 for xyz in pos for v in xyz): raise ValueError('non-grid input')
            traces.append((name,sha,ids,np.asarray(pos,dtype=np.int64)))
    counts=Counter(r[2] for r in traces)
    roster=min(counts,key=lambda k:(-counts[k],k))
    kept=sorted((name,sha,coords) for name,sha,ids,coords in traces if ids==roster)
    skipped.extend((name,sha,'different_full_correspondence') for name,sha,ids,_ in traces if ids!=roster)
    return kept,skipped


def floor_lengths(points,edges):
    v=points[edges[:,0]]-points[edges[:,1]]
    sq=np.einsum('ij,ij->i',v,v)
    roots=np.sqrt(sq).astype(np.int64)
    roots-=roots*roots>sq
    roots+=(roots+1)*(roots+1)<=sq
    if np.any(roots*roots>sq) or np.any((roots+1)**2<=sq): raise ValueError('invalid root')
    return roots


def classify(grid,seed):
    n,L=grid.shape[:2];x=grid/10000.;d=rna_scale(L);dlo,dhi=scale_interval(L)
    rng=np.random.default_rng(seed)
    pivot=rng.integers(n); ones=np.ones((1,L,1))
    posed=fit(x,x[pivot:pivot+1],ones); common_rt=[transform(v,z) for v,z in zip(x,posed)]
    graph=EdgeSet(L,full_edges(L));feat=graph.features(x)
    floors=np.stack([floor_lengths(p,graph.edges) for p in grid])
    ms=[]
    for _ in range(8):
        k=rng.permutation(L)[:2*(L//2)].reshape(-1,2)
        ms.append(graph.lookup[k[:,0],k[:,1]])
    ms=np.stack(ms)
    ii,jj=np.triu_indices(n,1)
    result={}
    for start in range(0,len(ii),32):
        a=ii[start:start+32];b=jj[start:start+32]
        z=fit(x[a],x[b],ones)
        lower,poses=improve(x[a],x[b],d,z)
        common=sites(posed[a],posed[b],d).mean(axis=1)
        for k,(i,j) in enumerate(zip(a,b)):
            state='U';stage='fractional_open';hi=1.; num=0;den=L*10**6
            if max(common[k],lower[k])>=.8:
                if common[k]>lower[k]:
                    r1,t1=common_rt[i];r2,t2=common_rt[j]
                    rot,trans=r1@r2.T,(t1-t2)@r2.T
                else: rot,trans=transform(x[i],poses[k])
                num,_,_=lower_bound(grid[i],grid[j],rot,trans,dlo)
                if 5*num>=4*den: state='A';stage='feasible_pose'
            if state=='U':
                w=penalties_for(feat[i],feat[j],d)
                ids=ms[np.argmax(w[ms].sum(axis=1))];mult=np.full(len(ids),2)
                hi=1-np.sum(w[ids])/L
                if hi>=.8:
                    c=graph.fractional(w);ids=c.ids;mult=c.twice;hi=1-c.shortfall(w)/L
                if hi<.8:
                    diff=abs(floors[i,ids]-floors[j,ids])
                    loss=sum(int(m)*edge_lower(max(0,int(v)-1),dhi) for m,v in zip(mult,diff))
                    den=2*L*UNIT;num=den-loss
                    if 5*num<4*den: state='R';stage='spacing'
            result[int(i),int(j)]={'label':state,'source':stage,'pose':max(common[k],lower[k]),
                                   'upper':hi,'num':num,'den':den,'nodes':0}
    return result


def group_search(pairs,grids,dhi,fn,limit,budget):
    # A surviving larger clique is a counterexample to the size certificate.
    # Test uncertain edges in this clique first. One exclusion invalidates it.
    n=len(grids);tried=set()
    for _ in range(budget):
        labels={e:r['label'] for e,r in pairs.items()}
        lo,hi=graph_bounds(labels,range(n),False)
        if len(lo)==len(hi): break
        edges=[(a,b) for ix,a in enumerate(hi) for b in hi[ix+1:]
               if labels[a,b]=='U' and (a,b) not in tried]
        if not edges: break
        e=min(edges,key=lambda edge:(pairs[edge]['upper'],edge));tried.add(e)
        stats=np.zeros(4,dtype=np.int64)
        flag=fn(grids[e[0]],grids[e[1]],grids.shape[1],dhi,limit,17,stats)
        if flag<0: raise ValueError('rigid search input outside integer domain')
        pairs[e]['nodes']=int(stats[0])
        if flag:
            pairs[e]['label']='R';pairs[e]['source']='rigid_cover'
    return len(tried)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('library',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--targets',nargs='+',default=['R1261','R1262','R1263','R1264','R1221s2','R1224s2','R1289'])
    p.add_argument('--nodes',type=int,default=4000);p.add_argument('--budget',type=int,default=20)
    a=p.parse_args(); ref=official(a.root/'scores.csv',a.targets); fn=load_search(a.library,local=True)
    with a.output.open('x') as dest, gzip.open(a.output.with_suffix('.pairs.csv.gz'),'xt') as edgefile, a.output.with_suffix('.models.csv').open('x') as roster:
        w=csv.writer(dest,lineterminator='\n');ew=csv.writer(edgefile,lineterminator='\n');mw=csv.writer(roster,lineterminator='\n')
        w.writerow('target stage models length accepted rejected open clique_size possible_size members selected_native_median pool_native_median selected_native_min selected_native_max rigid_queries seconds'.split())
        ew.writerow('target i j label source feasible_score float_upper bound_num bound_den rotation_cells'.split())
        mw.writerow('target model index sha256 status official_native'.split())
        for target in a.targets:
            members,skip=load_first(a.root/'submissions'/(target+'.tar.gz'))
            for name,sha,reason in skip:mw.writerow([target,name,'',sha,reason,''])
            n=len(members)
            grids=np.stack([r[2] for r in members]);L=grids.shape[1]
            native=[]
            for i,(name,sha,_) in enumerate(members):
                score=ref.get((target,name),np.nan);native.append(score)
                mw.writerow([target,name,i,sha,'included',score])
            start=perf_counter();pairs=classify(grids,SEED+int(target[1:].split('s')[0]));cost=perf_counter()-start
            for mode in ['pairwise','clique_queries']:
                calls=0
                if mode=='clique_queries':
                    start=perf_counter()
                    calls=group_search(pairs,grids,scale_interval(L)[1],fn,a.nodes,a.budget)
                    cost=perf_counter()-start
                labels={e:r['label'] for e,r in pairs.items()}
                lo,hi=graph_bounds(labels,range(n),False);c=Counter(labels.values())
                scores=np.array(native)[list(lo)]
                w.writerow([target,mode,n,L,c['A'],c['R'],c['U'],len(lo),len(hi),' '.join(members[i][0] for i in lo),
                            np.nanmedian(scores),np.nanmedian(native),np.nanmin(scores),np.nanmax(scores),calls,cost])
            for (i,j),r in pairs.items():ew.writerow([target,i,j,r['label'],r['source'],r['pose'],r['upper'],r['num'],r['den'],r['nodes']])
            dest.flush();roster.flush();edgefile.flush()


if __name__=='__main__': main()
