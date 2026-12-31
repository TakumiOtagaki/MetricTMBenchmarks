"""Merge monotone source-certified decisions and check the completed 1,000-model control."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def merge(labels,rotations,cuts,out,curvature=None):
    with np.load(labels) as z:state=z['state'].copy();ids=z['id']
    n=len(ids);by_id={int(v):k for k,v in enumerate(ids)}
    stages=[]
    for p in rotations:
        with np.load(p) as z:
            flat=z['flat'];neg=flat[z['negative'].astype(bool)];perm=z['permutation']
            if not np.all(flat[1:]>flat[:-1]) or np.any(flat<0) or np.any(flat>=len(state)):
                raise ValueError('Malformed rotation roster')
            if not np.all(np.sort(perm,axis=1)==np.arange(22)):
                raise ValueError('Invalid rotation-filter matching')
            if np.any(state[neg]==1):raise ArithmeticError('Rotation filter contradicts a feasible pose')
            recovered=int((state[neg]==0).sum());state[neg]=-1
            stages.append((p.name,len(flat),len(neg),recovered,0))
    for curvature in ([curvature] if isinstance(curvature,Path) else curvature or []):
        row_count=neg=pos=0
        with curvature.open() as f:
            for r in csv.DictReader(f):
                val={'A':1,'R':-1,'U':0}[r['answer']]
                a,b=sorted((by_id[int(r['archive_i'])],by_id[int(r['archive_j'])]))
                h=n*a-a*(a+1)//2+b-a-1
                if h!=int(r['flat']):raise ValueError('Different curvature pair roster')
                if val:
                    if state[h] and state[h]!=val:raise ArithmeticError('Curvature contradicts an existing certificate')
                    if not state[h]:neg+=int(val<0);pos+=int(val>0)
                    state[h]=val
                row_count+=1
        stages.append((curvature.name,row_count,'',neg,pos))
    for path in cuts:
        new_neg=new_pos=attempts=0
        with path.open() as f:
            for r in csv.DictReader(f):
                a,b=sorted((by_id[int(r['archive_i'])],by_id[int(r['archive_j'])]))
                h=n*a-a*(a+1)//2+b-a-1
                v=int(r['certified']);attempts+=1
                if v not in (-1,0,1):raise ValueError('Invalid three-valued certificate')
                if v:
                    if state[h] and state[h]!=v:raise ArithmeticError('Adaptive pair contradicts a prior certificate')
                    if not state[h]:new_pos+=int(v==1);new_neg+=int(v==-1)
                    state[h]=v
        stages.append((path.name,attempts,'',new_neg,new_pos))
    np.savez_compressed(out,id=ids,state=state)
    counts=np.bincount(state+1,minlength=3).tolist()
    meta=dict(negative=counts[0],open=counts[1],positive=counts[2],
              sha256=hashlib.sha256(state.tobytes()).hexdigest(),stages=stages)
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--rotation',type=Path,nargs='*',default=[])
    p.add_argument('--cuts',type=Path,nargs='*',default=[])
    p.add_argument('--curvature',type=Path,action='append',default=[])
    a=p.parse_args();merge(a.labels,a.rotation,a.cuts,a.out,a.curvature)
