"""Check every original threshold decision directly from source CIF decimal coordinates."""
import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np

import metrictm as tm
from benchmarks.certificate_audit import lower_bound, scale_interval, transform
from benchmarks.cif_trace import read_trace
from benchmarks.fractional_audit import lengths, replay as replay_matching, scale_upper
from benchmarks.fractional_pilot import groups
from benchmarks.test_split import SEED, OUT, rna_scale
from benchmarks.verify_witnesses import replay as replay_pose


def run(cache,fasta,dest):
    records=defaultdict(list)
    with gzip.open(OUT/'pairs.csv.gz','rt') as src:
        for row in csv.DictReader(src):
            if row['scale']=='rna':
                records[row['target']].append(row)
    with gzip.open(dest,'xt') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('target i j policy integer_label numerator denominator matching qx qy qz qw tx ty tz'.split())
        for target,models in sorted(groups().items()):
            seq=''.join((fasta/(target+'.fasta')).read_text().splitlines()[1:])
            L=len(seq)
            coords=[]; edges=[]; decimals=[]; grids=[]
            for model in models:
                sha=model['sha256']
                raw=(cache/(sha+'.cif')).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=sha:
                    raise ValueError(sha)
                _,dec,x=read_trace(raw,seq)
                source_grid=np.array([[int((Decimal(s)*10000).to_integral_value()) for s in point] for point in dec],dtype=np.int64)
                if not np.array_equal(source_grid,np.load(cache/(sha+'.grid.npy'))) or not np.array_equal(x,np.load(cache/(sha+'.npy'))):
                    raise ValueError('coordinate cache differs from source CIF')
                coords.append(x); grids.append(source_grid); edges.append(lengths(dec))
                decimals.append([[Fraction(s) for s in point] for point in dec])
            rng=np.random.default_rng(SEED+int(target,36))
            pivot=rng.integers(len(models))
            match=np.stack([rng.permutation(L)[:2*(L//2)].reshape(-1,2) for _ in range(8)])
            terms=[' '.join(f'{min(i,j)}-{max(i,j)}-2' for i,j in m) for m in match]
            features=[tm.matching_features(x,match) for x in coords]
            cf=[transform(x,tm.fit(x,coords[pivot])) for x in coords]
            d=rna_scale(L); dlo=scale_interval(L)[0]
            for row in records[target]:
                i,j=int(row['i']),int(row['j'])
                if float(row['match'])<.8:
                    loss=tm.two_point_penalty(abs(features[i]-features[j])/d).sum(axis=1)
                    k=int(loss.argmax())
                    a,b=replay_matching(terms[k],edges[i],edges[j],L,scale_upper(L))
                    writer.writerow([target,i,j,'matching','R' if 5*a<4*b else 'U',a,b,k,*(['']*7)])
                elif max(float(row['refined']),float(row['common']))>=.8:
                    x,y=coords[i],coords[j]
                    rx,tx=cf[i]; ry,ty=cf[j]
                    candidates=[(rx@ry.T,(tx-ty)@ry.T)]
                    z=tm.fit(x,y)
                    for step in range(11):
                        candidates.append(transform(x,z))
                        if step<10:
                            z=tm.fit(x,y,(1+tm.squared_scaled(z,y,d))**-2)
                    best=max(candidates,key=lambda rt:tm.score(x@rt[0]+rt[1],y,d))
                    _,quat,trans=lower_bound(grids[i],grids[j],*best,dlo)
                    witness=dict(zip(('qx','qy','qz','qw','tx','ty','tz'),(*quat,*trans)))
                    value=replay_pose(decimals[i],decimals[j],witness,Fraction(dlo,10000))
                    writer.writerow([target,i,j,'pose','A' if 5*value>=4 else 'U',value.numerator,value.denominator,'',*quat,*trans])
                else:
                    writer.writerow([target,i,j,'open','U',*(['']*10)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','fasta','dest'): p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.cache,a.fasta,a.dest)
