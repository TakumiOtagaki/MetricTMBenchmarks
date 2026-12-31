"""Reassemble the full threshold graph from source-replayed certificates and compare every byte."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_rigid_replay import score
from benchmarks.md_r2454_results import MANIFEST
from benchmarks.fractional_source_grids import ARCHIVE_SHA


def check(a):
    d=a.folder
    with np.load(a.source) as z:
        if str(z['source_sha256'])!=ARCHIVE_SHA['R2454']:raise ValueError('Source archive identity differs')
        ids=z['model_id'];raw=z['raw_decimal'].astype(object);units=z['raw_unit']
    n=len(ids);idx={int(v):i for i,v in enumerate(ids)}
    def flat(x,y):
        i,j=sorted((idx[int(x)],idx[int(y)]));return n*i-i*(i+1)//2+j-i-1
    state=np.full(n*(n-1)//2,-1,np.int8)
    with np.load(d/'fractional_source_replay.npz') as f:state[f['retained_flat']]=0
    steps=[]
    def tally(stage):steps.append([stage,*np.bincount(state+1,minlength=3).tolist()])
    def put(h,value):
        if np.any((state[h]!=0)&(state[h]!=value)):raise ArithmeticError('Source certificates disagree')
        state[h]=value
    tally('integer internal lengths and fractional matching')
    with MANIFEST.open() as f:subset=np.array([idx[int(r['archive_identifier'])] for r in csv.DictReader(f)])
    i,j=np.triu_indices(len(subset),1);i,j=np.minimum(subset[i],subset[j]),np.maximum(subset[i],subset[j])
    h=n*i-i*(i+1)//2+j-i-1
    with np.load(d.parent/'certified_labels.npz') as z:sm=z['R2454']
    put(h[sm==-1],-1);tally('known rigid or fractional exclusions in the 1000-model pool')
    with gzip.open(d/'initial_positive_witnesses.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            u,v=int(row['archive_i']),int(row['archive_j']);i,j=idx[u],idx[v];h=flat(u,v)
            if h!=int(row['flat']):raise ValueError('Feasible score archive ID mismatch')
            q=tuple(int(row[k]) for k in ('qx','qy','qz','qw'))
            t=tuple(int(row[k]) for k in ('tx','ty','tz'))
            if int(row['shift_den'])!=10**8:raise ValueError('Unexpected pose translation units')
            numerator=score(raw[i],units[i],raw[j],units[j],q,t)
            denominator=22*10**12
            if numerator!=int(row['lower_num']) or denominator!=int(row['lower_den']) or 5*numerator<4*denominator:
                raise ArithmeticError('Direct rational pose does not attain the claimed score')
            put(h,1)
    tally('direct rational feasible poses on original decimals')
    for stage in ('fast','deep'):
        with np.load(d/f'rotation_{stage}.npz') as z:fl=z['flat'];neg=z['negative'].astype(bool)
        rec=json.loads((d/f'rotation_{stage}_replay.json').read_text())
        if not rec['integer_root_and_rodrigues'] or int(neg.sum())!=rec['replayed_cuts']:raise ValueError('Unreplayed rotation outputs')
        put(fl[neg],-1);tally('replayed directed displacements '+stage)
    with gzip.open(d/'score_source_replay.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            if not int(row['replayed']):continue
            h=flat(row['archive_i'],row['archive_j'])
            if h!=int(row['flat']):raise ValueError('Inconsistent score-source key')
            put(h,-1)
    tally('score-space certificates from microangstrom enclosures')
    rec=json.loads((d/'required_rigid_replay.json').read_text())
    with (d/'required_rigid.csv').open() as f:rows=list(csv.DictReader(f))
    if rec['negative']!=len(rows):raise ValueError('Missing rigid replay')
    for row in rows:put(flat(row['archive_i'],row['archive_j']),int(row['certified']))
    tally('source-replayed translation and rotation covers')
    with (d/'last_source_swapped.csv').open() as f:
        for row in csv.DictReader(f):
            if row['cutoff']!='4/5' or row['certified']!='-1':raise ValueError('Expected strict upper cutoff')
            put(flat(row['archive_i'],row['archive_j']),-1)
    tally('exact source-grid Taylor test in reverse orientation')
    with np.load(d/'archive_complete.npz') as z:
        np.testing.assert_array_equal(z['id'],ids)
        diff=np.flatnonzero(z['state']!=state)
    with (d/'independent_graph_missing.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('flat','archive_i','archive_j'))
        first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
        for t in diff:
            i=np.searchsorted(first,t,side='right')-1;j=i+1+t-first[i];w.writerow((t,ids[i],ids[j]))
    result={'models':n,'pairs':len(state),'different_labels':len(diff),
            'sha256':hashlib.sha256(state.tobytes()).hexdigest(),'stages_negative_open_positive':steps}
    (d/'independent_graph.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
    if len(diff):raise ArithmeticError('Alternative certificates have incomplete coverage')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('folder',type=Path)
    check(ap.parse_args())
