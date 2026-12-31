"""Collapse exact proper-congruent trace models after the targeted clique checks."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from benchmarks.rigid_pilot import load_cutoff
from benchmarks.certificate_audit import scale_interval, lower_bound
from benchmarks.remaining_poses import explore
from benchmarks.test_split import SEED, rna_scale

from benchmarks.casp16_clique_recheck import maximal
from benchmarks.casp16_consensus import load_first
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.consensus_bounds import graph_bounds


def resolve(classes,states,kept,priority,fn,writer,target):
    first_attempt=set()
    length=len(kept[0][2])
    dlo,dhi=scale_interval(length)
    for budget in (12000,80000):
        seen=set()
        for _ in range(24):
            lo,hi=graph_bounds(states,range(len(classes)),False)
            if len(lo)==len(hi):
                return
            choices=[tuple(sorted((a,b))) for k,a in enumerate(hi) for b in hi[k+1:]]
            choices=[c for c in choices if states[c]=='U' and c not in seen]
            if not choices:
                break
            edge=min(choices,key=lambda z:(priority[z],z))
            seen.add(edge)
            i,j=sorted(classes[k][0] for k in edge)
            x,y=kept[i][2],kept[j][2]
            stats=np.zeros(4,dtype=np.int64)
            pose=['']*7
            num=den=''
            if edge not in first_attempt:
                first_attempt.add(edge)
                rng=np.random.default_rng([SEED,i,j,length])
                val,rot,tr,_,_=explore(x/10000.,y/10000.,rna_scale(length),rng,24,32)
                if val>=.8:
                    num,q,t=lower_bound(x,y,rot,tr,dlo)
                    den=length*10**6
                    if 5*num>=4*den:
                        states[edge]='A'
                        pose=[*q,*t]
            if states[edge]=='U':
                flag=fn(x,y,length,dhi,budget,18,stats,4,5,2)
                if flag<0:
                    raise ValueError('invalid integer input')
                if flag==1:
                    states[edge]='R'
            writer.writerow([target,i,j,budget,states[edge],*stats[:2],num,den,*pose])


def run(root,source,outputs,save,library=None,replay=None):
    if library is not None and replay is not None:
        raise ValueError('choose certificate generation or replay')
    prior=[]
    if replay is not None:
        with replay.open() as log:
            prior=list(csv.DictReader(log))
    with gzip.open(source.with_suffix('.pairs.csv.gz'),'rt') as f:
        all_pairs=list(csv.DictReader(f))
    with save.open('w',newline='') as f:
        if library is not None:
            fn=load_cutoff(library)
            attempt_stream=save.with_suffix('.attempts.csv').open('w',newline='')
            aw=csv.writer(attempt_stream)
            aw.writerow('target i j budget label rotations translations num den qx qy qz qw tx ty tz'.split())
        writer=csv.writer(f)
        writer.writerow('target models distinct accepted rejected open clique possible_size members'.split())
        for path in outputs:
            with path.open() as h:
                src=list(csv.DictReader(h))
            with path.with_suffix('.attempts.csv').open() as h:
                attempts=list(csv.DictReader(h))
            for rec in src:
                t=rec['target']
                kept,_=load_first(root/'submissions'/(t+'.tar.gz'))
                n=len(kept)
                labels={(int(r['i']),int(r['j'])):r['label'] for r in all_pairs if r['target']==t}
                for r in attempts:
                    if r['target']==t:
                        labels[int(r['i']),int(r['j'])]=r['decision']
                groups={}
                for i,(_,_,x) in enumerate(kept):
                    groups.setdefault(proper_key(x),[]).append(i)
                cl=list(groups.values())
                states={}
                values={(int(r['i']),int(r['j'])):float(r['float_upper']) for r in all_pairs if r['target']==t}
                priority={}
                for i,a in enumerate(cl):
                    for j,b in enumerate(cl[i+1:],i+1):
                        hits={labels[tuple(sorted((u,v)))] for u in a for v in b}
                        priority[i,j]=min(values[tuple(sorted((u,v)))] for u in a for v in b)
                        if 'A' in hits and 'R' in hits:
                            raise ValueError('duplicate-equivalent pairs conflict')
                        states[i,j]=next((v for v in ('A','R') if v in hits),'U')
                if replay is not None:
                    assigned={i:k for k,v in enumerate(cl) for i in v}
                    for record in prior:
                        if record['target']!=t:
                            continue
                        key=tuple(sorted(assigned[int(record[k])] for k in ('i','j')))
                        if states[key]!='U':
                            raise ValueError('duplicate quotient decision')
                        states[key]=record['label']
                if library is not None:
                    resolve(cl,states,kept,priority,fn,aw,t)
                    attempt_stream.flush()
                lo,hi=graph_bounds(states,range(len(cl)),False)
                for allowed,certified in (({'A'},lo),({'A','U'},hi)):
                    graph={i:set() for i in range(len(cl))}
                    for (i,j),v in states.items():
                        if v in allowed:
                            graph[i].add(j)
                            graph[j].add(i)
                    if maximal(graph)[0]!=len(certified):
                        raise ValueError('independent quotient clique enumeration disagreed')
                counts=[sum(v==s for v in states.values()) for s in ('A','R','U')]
                writer.writerow([t,n,len(cl),*counts,len(lo),len(hi),' '.join(kept[cl[k][0]][0] for k in lo)])

        if library is not None:
            attempt_stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('refinements',type=Path,nargs='+')
    p.add_argument('--library',type=Path)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    run(a.root,a.base,a.refinements,a.out,a.library,a.replay)
