"""Query only open edges that still permit a larger CASP16 consensus clique."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.rigid_pilot import load_cutoff
from benchmarks.casp16_consensus import load_first
from benchmarks.certificate_audit import lower_bound, scale_interval
from benchmarks.consensus_bounds import graph_bounds
from benchmarks.remaining_poses import explore
from benchmarks.test_split import rna_scale, SEED


def run(a):
    with gzip.open(a.input.with_suffix('.pairs.csv.gz'),'rt') as f:
        all_edges=list(csv.DictReader(f))
    with a.input.with_suffix('.models.csv').open() as f:
        roster={(r['target'],int(r['index'])): (r['model'],r['sha256']) for r in csv.DictReader(f) if r['status']=='included'}
    fn=load_cutoff(a.library)
    with a.output.open('x') as out, a.output.with_suffix('.attempts.csv').open('x') as attempts:
        w=csv.writer(out,lineterminator='\n'); h=csv.writer(attempts,lineterminator='\n')
        w.writerow('target models accepted rejected open clique possible_size members queries seconds'.split())
        h.writerow('target i j node_budget decision source rotation_cells translation_cells lower_num lower_den qx qy qz qw tx ty tz seconds'.split())
        for target in a.targets:
            members,_=load_first(a.root/'submissions'/(target+'.tar.gz'))
            if [(r[0],r[1]) for r in members]!=[roster[target,k] for k in range(len(members))]:raise ValueError('roster mismatch')
            geo=np.stack([v[2] for v in members]); L=geo.shape[1];scale=rna_scale(L);dlo,dhi=scale_interval(L)
            scores={};labels={}
            for r in all_edges:
                if r['target']!=target:continue
                key=(int(r['i']),int(r['j']))
                labels[key]=r['label']; scores[key]=float(r['float_upper'])
            n=len(members)
            if len(labels)!=n*(n-1)//2:raise ValueError('incomplete initial graph')
            # At a later budget revisit only edges still required by the possible clique.
            first_attempt=set(); calls=0
            start=perf_counter()
            for budget in a.nodes:
                seen=set()
                for _ in range(a.per_target):
                    lo,hi=graph_bounds(labels,range(n),False)
                    if len(lo)==len(hi):break
                    choices=[tuple(sorted((i,j))) for k,i in enumerate(hi) for j in hi[k+1:]]
                    choices=[e for e in choices if labels[e]=='U' and e not in seen]
                    if not choices:break
                    i,j=e=min(choices,key=lambda k:(scores[k],k))
                    seen.add(e);calls+=1;tick=perf_counter();stats=np.zeros(4,np.int64)
                    witness=['']*7;num='';den='';source='cutoff_cover'
                    if e not in first_attempt:
                        first_attempt.add(e)
                        rng=np.random.default_rng([SEED,i,j,L])
                        value,rot,tr,_,_=explore(geo[i]/10000,geo[j]/10000,scale,rng,24,32)
                        if value>=.8:
                            num,q,t=lower_bound(geo[i],geo[j],rot,tr,dlo)
                            den=L*10**6;witness=[*q,*t]
                            if 5*num>=4*den:
                                labels[e]='A';source='attained_pose'
                    if labels[e]=='U':
                        flag=fn(geo[i],geo[j],L,dhi,budget,a.depth,stats,4,5,a.mode)
                        if flag<0:raise ValueError('invalid range')
                        if flag:labels[e]='R'
                    h.writerow([target,i,j,budget,labels[e],source,*stats[:2],num,den,*witness,perf_counter()-tick]);attempts.flush()
            lo,hi=graph_bounds(labels,range(n),False);c=Counter(labels.values())
            w.writerow([target,n,c['A'],c['R'],c['U'],len(lo),len(hi),' '.join(members[i][0] for i in lo),calls,perf_counter()-start]);out.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','library','input','output'):p.add_argument(name,type=Path)
    p.add_argument('--targets',nargs='+',default=['R1261','R1262','R1263','R1264','R1221s2','R1224s2','R1289'])
    p.add_argument('--nodes',nargs='+',type=int,default=[12000,80000])
    p.add_argument('--per-target',type=int,default=24)
    p.add_argument('--mode',type=int,default=2,choices=range(5))
    p.add_argument('--depth',type=int,default=18)
    run(p.parse_args())
