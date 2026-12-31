"""Verify group-size breakpoints by enumerating possible cliques and replaying their cuts."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.md_r2454_results import maximal_cliques
from benchmarks.md_r2454_rigid_replay import enclosure
from benchmarks.md_verify_quartet import place,score
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.md_r2454_adaptive_edges import Certifier


def verify(a):
    with np.load(a.labels) as z:ids=z['id'];state=z['state']
    with np.load(a.source) as z:
        np.testing.assert_array_equal(ids,z['model_id']);raw=z['raw_decimal'];units=z['raw_unit']
    n=len(ids);indices={int(k):i for i,k in enumerate(ids)}
    first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
    fl=np.flatnonzero(state>=0);x=np.searchsorted(first,fl,side='right')-1;y=x+1+fl-first[x]
    maximal=[tuple(map(int,ids[np.asarray(g)])) for g in maximal_cliques(x,y,np.ones(len(x),dtype=bool))]
    kernel=load_kernel(a.curvature,variable_cutoff=True)
    rigid=Certifier(a.source,a.rigid)
    merged=[]
    for k in (7,6,5,4,3):
        base=f'bottleneck_{k}';meta=json.loads((a.folder/f'{base}.json').read_text())
        tau=Fraction(meta['strict_upper']);cuts=set()
        with (a.folder/f'{base}_scores.csv').open() as f:
            for r in csv.DictReader(f):
                if r['label']!='R':continue
                e=int(r['archive_i']),int(r['archive_j']);ii,jj=map(indices.get,e)
                cutoff=Fraction(int(r['cutoff_num']),int(r['cutoff_den']))
                if cutoff>tau:continue
                if units[ii]!=1000 or units[jj]!=1000:raise ValueError('Original decimal units differ')
                xx=np.ascontiguousarray(raw[ii]*1000,np.int64);yy=np.ascontiguousarray(raw[jj]*1000,np.int64)
                zz=np.zeros(22,np.int64);ss=zz[:8].copy();qq=zz[:4].copy()
                v=kernel(xx,yy,22,600000,0,int(r['cap']),zz,np.ones(22,np.int64),1,1,1,ss,zz.copy(),qq,cutoff.numerator,cutoff.denominator)
                if v!=1 or ss[0]!=int(r['nodes']):raise ArithmeticError('Score exclusion did not replay')
                cuts.add(tuple(sorted(e)))
        with (a.folder/f'{base}_rigid.csv').open() as f:
            for r in csv.DictReader(f):
                if r['certified']!='-1':continue
                cutoff=Fraction(int(r['cutoff_num']),int(r['cutoff_den']))
                if cutoff>tau:continue
                e=int(r['archive_i']),int(r['archive_j']);ii,jj=map(indices.get,e)
                read=lambda field:list(map(int,r[field].split()))
                scale=int(r['units_per_A'])
                xx=enclosure(raw[ii].astype(object),units[ii],read('cover_qx'),scale)
                yy=enclosure(raw[jj].astype(object),units[jj],read('cover_qy'),scale)
                w=np.array(read('weights'),np.int64);sse=int(r['weighted_sse_floor'])
                if sse>weighted_floor(xx,yy,w):raise ArithmeticError('Invalid weighted least-squares floor')
                ss=np.zeros(4,np.int64)
                v=rigid.fn(xx,yy,22,3*scale//5,int(r['node_limit']),int(r['translation_depth']),ss,cutoff.numerator,cutoff.denominator,4,w,sse)
                if v!=1 or tuple(ss[:2])!=(int(r['rotations']),int(r['translations'])):raise ArithmeticError('Rigid exclusion failed')
                cuts.add(tuple(sorted(e)))
        groups={g for m in maximal if len(m)>=k for g in combinations(sorted(m),k)}
        if any(not any(e in cuts for e in combinations(g,2)) for g in groups):
            raise ArithmeticError('Some possible group has no certified weaker edge')
        sub=a.folder/('septet_3' if k==7 else base)
        with (sub/'optimized_common_poses.csv').open() as f:records=list(csv.DictReader(f))
        group=tuple(sorted(int(r['archive_id']) for r in records))
        if group not in groups:raise ValueError('Common-frame group absent from possible graph')
        placed={}
        for r in records:
            v=int(r['archive_id']);ii=indices[v]
            points=[[Fraction(int(z),int(units[ii])) for z in row] for row in raw[ii]]
            placed[v]=place(r,points)
        minimum=min(score(placed[u],placed[v]) for u,v in combinations(group,2))
        if minimum>=tau:raise ArithmeticError('Simultaneous lower and global strict upper conflict')
        floor=int(10**12*minimum)
        if floor!=json.loads((sub/'optimized_common.json').read_text())['min_common_floor12']:
            raise ArithmeticError('Common-frame source witness did not replay')
        merged.append((k,len(groups),len(cuts),' '.join(map(str,group)),floor,10**12,tau.numerator,tau.denominator))
        print(k,len(groups),len(cuts),floor,tau,flush=True)
    with (a.folder/'group_persistence.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('members groups_at_base used_strict_cuts witness_members common_lower_num common_lower_den global_upper_num global_upper_den'.split());w.writerows(merged)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','labels','folder','curvature','rigid'):p.add_argument(k,type=Path)
    verify(p.parse_args())
