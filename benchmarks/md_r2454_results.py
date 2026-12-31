"""Collect certified decisions and identify pairwise-compatible prediction groups."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_cover import LABELS, MANIFEST


def maximal_cliques(x, y, include):
    adjacent={}
    for a,b in zip(x[include].tolist(),y[include].tolist()):
        adjacent.setdefault(a,set()).add(b)
        adjacent.setdefault(b,set()).add(a)
    cliques=[]

    def visit(chosen, candidates, seen):
        if not candidates and not seen:
            cliques.append(tuple(sorted(chosen)))
            return
        pivot=max(candidates|seen,key=lambda v:len(candidates&adjacent[v]))
        for v in sorted(candidates-adjacent[pivot]):
            visit(chosen+[v],candidates&adjacent[v],seen&adjacent[v])
            candidates.remove(v)
            seen.add(v)

    if adjacent:
        visit([],set(adjacent),set())
    cliques.sort(key=lambda c:(-len(c),c))
    return cliques


def collect(folder, passes, poses):
    with MANIFEST.open() as f:
        ids=np.array([int(r['archive_identifier']) for r in csv.DictReader(f)])
    n=len(ids)
    with np.load(LABELS) as z:
        states=z['R2454'].copy()
    x,y=np.triu_indices(n,1)
    index=np.full((n,n),-1,dtype=int)
    index[x,y]=np.arange(len(x))
    original=states.copy()
    summary=[]
    def record(method, tested, newnegative, newpositive):
        summary.append((method,tested,newnegative,newpositive,np.count_nonzero(states==-1),
                        np.count_nonzero(states==1),np.count_nonzero(states==0)))
    record('starting_certificates',len(states),np.count_nonzero(states==-1),np.count_nonzero(states==1))
    if poses:
        count=0
        with gzip.open(poses,'rt') as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            i,j=int(row['i']),int(row['j'])
            if int(row['archive_i'])!=ids[i] or int(row['archive_j'])!=ids[j]:
                raise ArithmeticError('Source ID mismatch')
            k=index[i,j]
            if k<0 or original[k]!=0:
                raise ArithmeticError('Unexpected pose pair')
            if int(row['accepted']):
                if 5*int(row['lower_num'])<4*int(row['lower_den']):
                    raise ArithmeticError('Pose lower bound below cutoff')
                if states[k]==0:
                    states[k]=1
                    count+=1
        record('additional_pose_search',len(rows),0,count)
    for path in passes:
        count=0
        with path.open() as f:
            rows=list(csv.DictReader(f))
        used=set()
        for row in rows:
            i,j=int(row['i']),int(row['j'])
            k=index[i,j]
            if k<0 or k in used or original[k]!=0:
                raise ArithmeticError('Invalid cover pair')
            used.add(k)
            if int(row['archive_i'])!=ids[i] or int(row['archive_j'])!=ids[j]:
                raise ArithmeticError('Archive ID mismatch')
            state=int(row['rejected'])
            if state not in (0,1):
                raise ArithmeticError('Unknown cover return code')
            if state:
                if states[k]==1:
                    raise ArithmeticError('Cover conflicts with a verified pose')
                if states[k]==0:
                    states[k]=-1
                    count+=1
        record(path.stem,len(rows),count,0)
    np.savez_compressed(folder/'certified_labels.npz',R2454=states)
    with (folder/'summary.csv').open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('stage','tested','new_reject','new_accept','total_reject','total_accept','open'))
        w.writerows(summary)
    for name,state in [('qualifying_pairs',1),('unresolved_pairs',0)]:
        with (folder/f'{name}.csv').open('w') as out:
            w=csv.writer(out,lineterminator='\n')
            w.writerow(('i','j','archive_i','archive_j'))
            for a,b in zip(x[states==state],y[states==state]):
                w.writerow((a,b,ids[a],ids[b]))
    pos=maximal_cliques(x,y,states==1)
    possible=maximal_cliques(x,y,states>=0)
    with (folder/'maximal_certified_cliques.csv').open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('size','local_ids','archive_ids'))
        for group in pos:
            w.writerow((len(group),' '.join(map(str,group)),' '.join(str(ids[a]) for a in group)))
    vertices=np.unique(np.concatenate((x[states==1],y[states==1])))
    cliques=Counter(map(len,pos))
    print('label digest',hashlib.sha256(states.tobytes()).hexdigest())
    print('certified incident vertices',len(vertices),'maximal cliques',dict(cliques))
    print('largest clique lower/upper',max(map(len,pos),default=1),max(map(len,possible),default=1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--passes',type=Path,nargs='+',required=True)
    p.add_argument('--poses',type=Path)
    args=p.parse_args()
    collect(args.folder,args.passes,args.poses)
