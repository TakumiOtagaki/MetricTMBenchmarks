"""Choose one replayable rigid certificate for each pair left by the score-space passes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_adaptive_edges import HEADER


def run(a):
    with np.load(a.labels) as z:ids=z['id'];state=z['state']
    n=len(ids);idx={int(v):i for i,v in enumerate(ids)}
    def key(x,y):
        i,j=sorted((idx[int(x)],idx[int(y)]));return n*i-i*(i+1)//2+j-i-1
    for path in a.curvature:
        with path.open() as f:
            for r in csv.DictReader(f):
                v={'A':1,'U':0,'R':-1}[r['answer']];h=key(r['archive_i'],r['archive_j'])
                if int(r['flat'])!=h:raise ValueError('Curvature ID mismatch')
                if v and state[h] and state[h]!=v:raise ValueError('Contradictory source decisions')
                if v:state[h]=v
    needed=set(np.flatnonzero(state==0));selected={}
    for path in a.cuts:
        with path.open() as f:
            for row in csv.DictReader(f):
                v=int(row['certified']);h=key(row['archive_i'],row['archive_j'])
                if v and state[h] and state[h]!=v:raise ValueError('Conflicting recorded rigid proof')
                if h not in needed or not v:continue
                if h in selected and int(selected[h][1]['certified'])!=v:raise ValueError('Contradictory rigid proofs')
                if h not in selected or float(row['translations'])<float(selected[h][1]['translations']):
                    selected[h]=(path.name,row)
    with (a.folder/'required_rigid.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['original_file',*HEADER],lineterminator='\n');w.writeheader()
        for h,(path,r) in sorted(selected.items()):
            w.writerow(dict(original_file=path,**{k:r[k] for k in HEADER}))
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    with (a.folder/'required_other.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['flat','archive_i','archive_j'])
        for h in sorted(needed-set(selected)):
            i=np.searchsorted(starts,h,side='right')-1;j=i+1+h-starts[i];w.writerow((h,ids[i],ids[j]))
    meta={'open_after_curvature':len(needed),'with_recorded_rigid_certificate':len(selected),'remaining':len(needed)-len(selected)}
    (a.folder/'required_rigid.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path);p.add_argument('folder',type=Path)
    p.add_argument('--curvature',type=Path,nargs='+',required=True);p.add_argument('--cuts',type=Path,nargs='+',required=True)
    run(p.parse_args())
