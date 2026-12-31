"""Compare single-start and four half-chain starts on the local RNA3D-Decoy coverage roster."""
import argparse
import csv
import hashlib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import lower_bound, scale_interval, transform
from benchmarks.cif_trace import read_trace
from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites
from benchmarks.verify_witnesses import replay


def audit(roster, fasta_root, output, coordinates=None):
    groups = defaultdict(list)
    with roster.open() as stream:
        for row in csv.DictReader(stream,delimiter=',' if roster.suffix=='.csv' else '\t'):
            if row.get('status','ok') == 'ok' and row['method'] != 'native':
                groups[row['level'],row['target']].append(row)
    with (output/'decoy-pairs.csv').open('w') as pf, (output/'decoy-inputs.csv').open('w') as mf, (output/'decoy-witnesses.csv').open('w') as wf:
        pairs, manifest, witnesses = (csv.writer(f, lineterminator='\n') for f in (pf, mf, wf))
        pairs.writerow('level target L a b center_accept direct_accept distance_reject single10 best4'.split())
        manifest.writerow('level target method path sha256 usable'.split())
        witnesses.writerow('level target a b single200 lower_num lower_den qx qy qz qw tx ty tz'.split())
        for (level,target), rows in sorted(groups.items()):
            seqfile = fasta_root/level/'fasta'/(target+'.fasta')
            if level=='level3':
                seqfile = fasta_root/level/'fasta'/'rna'/(target+'_rna.fasta')
            seq = ''.join(seqfile.read_text().splitlines()[1:]).strip()
            models, decimals, names = [], [], []
            for r in sorted(rows, key=lambda r:r['method']):
                member=r.get('member') or r['path']
                raw=((coordinates or roster.parent)/member).read_bytes()
                digest=hashlib.sha256(raw).hexdigest()
                if r.get('sha256',digest)!=digest:
                    raise ValueError(f'Unexpected source for {member}')
                _, dec, xyz = read_trace(raw,seq)
                manifest.writerow([level,target,r['method'],member,digest,int(xyz is not None)])
                if xyz is not None:
                    models.append(xyz)
                    names.append(r['method'])
                    decimals.append(dec)
            if len(models)<2 or len(seq)<4:
                continue
            co=np.stack(models)
            L=len(seq)
            d=rna_scale(L)
            i,j=np.triu_indices(len(co),1)
            x,y=co[i],co[j]
            frame, features=index(co,SEED)
            common=sites(frame[i],frame[j],d).mean(axis=1)
            ordinary=fit(x,y,np.ones((1,L,1)))
            direct=sites(ordinary,y,d)
            single=refinement(x,y,d,direct)
            upper=matching(features,i,j,d,L)
            spoke=np.ones(len(co))
            spoke[j[i==0]]=direct[i==0].mean(axis=1)
            center=(i!=0)&((np.sqrt(1-spoke[i])+np.sqrt(1-spoke[j]))<=np.sqrt(.2))
            accepted=(common>=.8)|((i==0)&(spoke[j]>=.8))
            best=single.copy()
            poses=ordinary.copy()
            for start in np.linspace(0,L-L//2,4,dtype=int):
                weights=np.zeros((1,L,1))
                weights[:,start:start+L//2]=1
                pose=fit(x,y,weights)
                for step in range(11):
                    values=sites(pose,y,d)
                    scores=values.mean(axis=1)
                    better=scores>best
                    poses[better]=pose[better]
                    best=np.maximum(best,scores)
                    if step<10:
                        pose=fit(x,y,values[:,:,None]**2)
            for k,(a,b) in enumerate(zip(i,j)):
                pairs.writerow([level,target,L,names[a],names[b],int(center[k]),int(accepted[k]),int(upper[k]<.8),single[k],best[k]])
                if any(single[k]<t<=best[k] for t in (.5,.6,.7,.8,.9)):
                    rot,trans=transform(x[k],poses[k])
                    dlo=scale_interval(L)[0]
                    _,q,t=lower_bound(np.rint(x[k]*10000).astype('int64'),np.rint(y[k]*10000).astype('int64'),rot,trans,dlo)
                    params=dict(zip('qx qy qz qw tx ty tz'.split(),(*q,*t)))
                    exact=[[list(map(Fraction,pt)) for pt in decimals[m]] for m in (a,b)]
                    lower=replay(*exact,params,Fraction(dlo,10000))
                    z=ordinary[k:k+1]
                    for _ in range(200):
                        z=fit(x[k:k+1],y[k:k+1],sites(z,y[k:k+1],d)[:,:,None]**2)
                    witnesses.writerow([level,target,names[a],names[b],sites(z,y[k:k+1],d).mean(),lower.numerator,lower.denominator,*q,*t])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('roster','fasta_root','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--coordinates',type=Path)
    args=parser.parse_args();args.output.mkdir(exist_ok=True)
    audit(args.roster,args.fasta_root,args.output,args.coordinates)
