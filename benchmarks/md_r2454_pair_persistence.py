"""Independently check the last (size-two) group breakpoint against every retained .80 edge."""
import argparse
import csv
import gzip
import json
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.md_r2454_adaptive_edges import Certifier
from benchmarks.md_verify_quartet import place,score


def run(a):
    tick=process_time()
    with a.interval.open() as f:rec,=list(csv.DictReader(f))
    pair=int(rec['model_i']),int(rec['model_j'])
    cutoff=Fraction(rec['upper_strict'])
    other=Fraction(91,100)
    with np.load(a.source) as z:ids=z['model_id'];raw=z['raw_decimal'];units=z['raw_unit']
    idx={v:k for k,v in enumerate(ids)}
    original=lambda u:[[Fraction(int(c),int(units[idx[u]])) for c in row] for row in raw[idx[u]]]
    attained=score(place(rec,original(pair[0])),np.array(original(pair[1]),dtype=object))
    if attained<other or int(attained*10**12)!=int(rec['improved_lower_floor12']):raise ArithmeticError('Original pose score differs')
    with np.load(a.labels) as z:
        np.testing.assert_array_equal(z['id'],ids);states=z['state']
    if np.any(states==0):raise ValueError('A complete .80 graph is required')
    n=len(ids);first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
    flat=np.flatnonzero(states==1);left=np.searchsorted(first,flat,side='right')-1;right=left+1+flat-first[left]
    fn=load_kernel(a.curvature,variable_cutoff=True)
    zeros=np.zeros(22,np.int64);ones=np.ones(22,np.int64);stats=np.empty(8,np.int64);w=ones.copy();q=w[:4].copy()
    engine=Certifier(a.source,a.rigid);open_rows=[];nscore=nrigid=0
    with gzip.open(a.folder/'pair_persistence.csv.gz','wt') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('flat archive_i archive_j cutoff_num cutoff_den certifier cap nodes rejected'.split())
        for h,i,j in zip(flat,left,right):
            ei,ej=int(ids[i]),int(ids[j])
            if (ei,ej)==tuple(sorted(pair)):continue
            if units[i]!=1000 or units[j]!=1000:raise ValueError('Positive edge does not have milliangstrom coordinates')
            x=np.ascontiguousarray(raw[i]*1000,np.int64);y=np.ascontiguousarray(raw[j]*1000,np.int64)
            for cap in (32,512,8192):
                v=fn(x,y,22,600000,0,cap,zeros,ones,1,1,0,stats,w,q,other.numerator,other.denominator)
                if v not in (0,1):raise ArithmeticError('Invalid integer score test')
                if v:break
            if v:nscore+=1
            out.writerow((h,ei,ej,other.numerator,other.denominator,'score',cap,stats[0],v))
            if v:continue
            r=engine.one(ei,ej,30000,25,True,(other.numerator,other.denominator))
            out.writerow((h,ei,ej,other.numerator,other.denominator,'rigid',30000,r[10],int(r[0]==-1)))
            if r[0]==-1:nrigid+=1
            else:open_rows.append((ei,ej))
    with (a.folder/'pair_winner_upper.csv').open() as f:
        final,=list(csv.DictReader(f))
        if {int(final['archive_i']),int(final['archive_j'])}!=set(pair) or int(final['certified'])!=-1 or Fraction(final['cutoff'])!=cutoff:
            raise ValueError('Missing independent upper score for the leading pair')
    if len(flat)!=1+nscore+nrigid+len(open_rows):raise ArithmeticError('Source edge accounting mismatch')
    with a.fine_replay.open() as f:
        proven=[Fraction(r['threshold']) for r in csv.DictReader(f) if
                (int(r['archive_i']),int(r['archive_j']))==pair and r['negative']=='True'
                and int(r['leaves'])==0 and int(r['pending'])==0]
    top=min([cutoff,*proven])
    if not attained<top:raise ArithmeticError('Source feasible score conflicts with the tighter independent exclusion')
    data=dict(size=2,feasible_edges_at_080=len(flat),winner_members=pair,attained_floor12=int(attained*10**12),
              strict_upper=str(top),independent_exact_rigid_upper=str(cutoff),other_edges_strict_upper=str(other),score_space_cuts=nscore,rigid_cuts=nrigid,additional_open_edges=open_rows,
              last_pair_cut='exact stationary pose cover',cpu_s=process_time()-tick)
    (a.folder/'pair_persistence.json').write_text(json.dumps(data,indent=2)+'\n');print(data,flush=True)
    if open_rows:raise ArithmeticError('Unresolved eligible score')
    with (a.folder/'group_persistence.csv').open() as f:rows=list(csv.reader(f))
    with (a.folder/'group_persistence_all.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerows(rows)
        wr.writerow((2,len(flat),len(flat),' '.join(map(str,pair)),int(attained*10**12),10**12,top.numerator,top.denominator))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for v in ('source','labels','interval','folder','curvature','rigid'):ap.add_argument(v,type=Path)
    ap.add_argument('--fine-replay',type=Path,default=Path('results/extended_study/weight_precision_R2454_top_replay.csv'))
    run(ap.parse_args())
