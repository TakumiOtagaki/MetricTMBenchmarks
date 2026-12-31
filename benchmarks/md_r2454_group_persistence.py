"""Bound the largest attainable minimum pair score among all groups of a fixed size."""
import argparse
import csv
import gzip
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.md_r2454_adaptive_edges import Certifier,HEADER
from benchmarks.md_r2454_hitting import enumerate_k
from benchmarks.weight_pose_probe import direct_scores


def run(a):
    clock=process_time()
    with np.load(a.labels) as z:
        ids=z['id'];state=z['state']
    n=len(ids);start=np.arange(n,dtype=np.int64);start=n*start-start*(start+1)//2
    flat=np.flatnonzero(state>=0);i=np.searchsorted(start,flat,side='right')-1;j=i+1+flat-start[i]
    positive={}
    with gzip.open(a.folder/'initial_positive_witnesses.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            e=tuple(sorted(map(int,(r['archive_i'],r['archive_j']))))
            positive[e]=Fraction(int(r['lower_num']),int(r['lower_den']))
    for path in a.folder.glob('septet_*/group_*.csv'):
        with path.open() as f:
            for row in csv.DictReader(f):
                if 'score_floor' not in row or row['archive_j']=='mean':continue
                e=tuple(sorted((int(row['archive_i']),int(row['archive_j']))))
                positive[e]=max(positive[e],Fraction(int(row['score_floor']),int(row['denominator'])))
    with np.load(a.source) as z:
        np.testing.assert_array_equal(ids,z['model_id'])
        units=z['raw_unit'];raw=z['raw_decimal']
    indexes={int(v):k for k,v in enumerate(ids)}
    kernel=load_kernel(a.curvature,variable_cutoff=True)
    engine=Certifier(a.source,a.rigid)
    upper={}
    covered=set()
    base=f'bottleneck_{a.k}'
    fields=['archive_i','archive_j','cutoff_num','cutoff_den','kind','label','lower_num','lower_den','cap','nodes','weights','quaternion']
    groups=enumerate_k(n,i,j,a.clique,a.k,500000)
    if len(groups)==500000:raise ValueError('clique list truncated')
    groups=[tuple(sorted(map(int,ids[g]))) for g in groups]
    edges=[list(combinations(g,2)) for g in groups]
    if not groups:raise ValueError('no possible group')
    with (a.folder/f'{base}_scores.csv').open('w') as cf,(a.folder/f'{base}_rigid.csv').open('w') as rf:
        cw=csv.writer(cf,lineterminator='\n');cw.writerow(fields)
        rw=csv.writer(rf,lineterminator='\n');rw.writerow(['cutoff_num','cutoff_den',*HEADER])
        tested=0
        while True:
            floors=[min(positive.get(e,Fraction(0)) for e in h) for h in edges]
            best=int(np.argmax(floors));lower=floors[best]
            tau=Fraction((lower.numerator*10**5//lower.denominator)+a.margin,10**5)
            unresolved=[idx for idx,h in enumerate(edges) if all(e not in upper or upper[e]>tau for e in h)]
            if not unresolved:break
            hits=Counter(e for idx in unresolved for e in edges[idx] if positive.get(e,0)<tau and (e,tau) not in covered)
            if not hits:break
            e=max(hits,key=lambda edge:(hits[edge],-float(positive.get(edge,0)),-edge[0],-edge[1]))
            u,v=e;ui,vi=indexes[u],indexes[v]
            if units[ui]!=1000 or units[vi]!=1000:raise ValueError('Expected exact milliangstrom source coordinates')
            x=np.ascontiguousarray(raw[ui]*1000,dtype=np.int64);y=np.ascontiguousarray(raw[vi]*1000,dtype=np.int64)
            z=np.zeros(22,np.int64);ones=np.ones(22,np.int64);stats=np.zeros(8,np.int64);w=z.copy();q=z[:4].copy()
            status=kernel(x,y,22,600000,0,a.cap,z,ones,1,1,1,stats,w,q,tau.numerator,tau.denominator)
            if status not in (0,1,2):raise ArithmeticError('Kernel rejected valid exact source')
            exact=Fraction(0)
            if status==2:
                ratios=direct_scores(x.astype(object),y.astype(object),600000,w,q)
                exact=sum(Fraction(nu,de) for nu,de in ratios)/22
                if exact<tau:raise ArithmeticError('Feasible certificate did not replay')
                positive[e]=max(positive.get(e,0),exact)
            if status==1:upper[e]=min(upper.get(e,1),tau)
            floor=exact.numerator*10**12//exact.denominator
            cw.writerow([u,v,tau.numerator,tau.denominator,'exact score box',{0:'U',1:'R',2:'A'}[status],floor,10**12,a.cap,int(stats[0]),' '.join(map(str,w)),' '.join(map(str,q))]);cf.flush()
            if status==0:
                ret=engine.one(u,v,a.rigid_nodes,a.depth,True,(tau.numerator,tau.denominator))
                label=ret[0];exact=Fraction(ret[1],ret[2]);positive[e]=max(positive.get(e,0),exact)
                if label==-1:upper[e]=min(upper.get(e,1),tau)
                rw.writerow([tau.numerator,tau.denominator,u,v,*ret,a.rigid_nodes,a.depth]);rf.flush()
            covered.add((e,tau));tested+=1
            if tested%100==0:print('k',a.k,'tested',tested,'possible',len(unresolved),'lower',float(lower),flush=True)
    meta=dict(size=a.k,candidate_groups_at_080=len(groups),groups_not_excluded_at_upper=len(unresolved),group_witness=groups[best],
              attainable_score_floor12=lower.numerator*10**12//lower.denominator,strict_upper=str(tau) if not unresolved else None,
              attempted_threshold=str(tau),edge_threshold_queries=tested,elapsed_cpu_s=process_time()-clock)
    (a.folder/f'{base}.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','labels','folder','clique','curvature','rigid'):p.add_argument(k,type=Path)
    p.add_argument('k',type=int);p.add_argument('--margin',type=int,default=12)
    p.add_argument('--cap',type=int,default=2048);p.add_argument('--rigid-nodes',type=int,default=30000)
    p.add_argument('--depth',type=int,default=23)
    args=p.parse_args();run(args)
