"""Merge sparse, proved curvature answers into a flat upper-triangle label array."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def merge(labels,answers,out):
    with np.load(labels) as f:
        ids=f['id'];state=f['state'].copy()
    n=len(ids)
    starts=np.arange(n,dtype=np.int64)*(2*n-1-np.arange(n,dtype=np.int64))//2
    new=[0,0,0]
    with answers.open() as f:
        for row in csv.DictReader(f):
            outcome={'R':-1,'A':1,'U':0}[row['answer']]
            if not outcome:continue
            k=int(row['flat']);i=np.searchsorted(starts,k,side='right')-1;j=i+1+k-starts[i]
            if ids[i]!=int(row['archive_i']) or ids[j]!=int(row['archive_j']):
                raise ValueError('source identifier mismatch')
            if state[k] and state[k]!=outcome:raise ValueError('incompatible classifications')
            new[outcome+1]+=int(state[k]==0)
            state[k]=outcome
    np.savez_compressed(out,id=ids,state=state)
    meta=dict(negative=int((state<0).sum()),positive=int((state>0).sum()),open=int((state==0).sum()),
              new_negative=new[0],new_positive=new[2],parent=str(labels),answers=str(answers),
              sha256=hashlib.sha256(state.tobytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('labels','answers','out'):p.add_argument(arg,type=Path)
    a=p.parse_args();merge(a.labels,a.answers,a.out)
