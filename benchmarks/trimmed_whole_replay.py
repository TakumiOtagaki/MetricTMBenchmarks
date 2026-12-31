"""Verify full-chain trimmed-SSE certificates from saved integer thresholds."""
import argparse
import csv
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.fractional_audit import UNIT
from benchmarks.trimmed_envelope_audit import horn_from_sums,integer_group_loss,integer_statistics
from benchmarks.trimmed_envelope_replay import verify_terms
from benchmarks.trimmed_whole_audit import compact_sums,convolution,lowered_sse,omitted_proof


def verify_whole(x,y,dhi,proof):
    blocks,full=proof
    stats=integer_statistics(x,y)
    n=len(x)
    curve=[0]*(n+1)
    for partition in blocks:
        if sorted(i for ids,_ in partition for i in ids)!=list(range(n)):
            raise ArithmeticError('invalid residue partition')
        acc=[0]
        for ids,thresholds in partition:
            if len(thresholds)!=len(ids)+1 or thresholds[:2]!=[0,0] or min(thresholds)<0:
                raise ArithmeticError('invalid block thresholds')
            local=[0,0]
            for k in range(2,len(ids)+1):
                val=thresholds[k]
                for group in combinations(ids,k):
                    if val and not horn_from_sums(stats[list(group)].sum(axis=0),k,val):
                        raise ArithmeticError('block subset fails exact Horn threshold')
                local.append(lowered_sse(val,k))
            acc=convolution(acc,local)
        curve=list(map(max,curve,acc))
    sums=compact_sums(x,y)
    for drop,v in enumerate(full):
        if v<0 or drop>=n:
            raise ArithmeticError('invalid omitted-subset threshold')
        omitted_proof(sums,drop,v,False)
        k=n-drop
        val=lowered_sse(v,k)
        for j in range(k,n+1):
            curve[j]=max(curve[j],j*val//k)
    den=n*UNIT
    return den-integer_group_loss(curve,dhi*dhi),den


def replay(file,archive):
    with np.load(archive) as z:
        x,ids,units=z['grid'],z['model_id'],int(z['units'])
        if str(z['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('unexpected R2454 source digest')
    dhi=(3*units+4)//5
    seen=set()
    hits=0
    with gzip.open(file,'rt') as f:
        for r in csv.DictReader(f):
            i,j=int(r['i']),int(r['j'])
            if (ids[i]!=int(r['archive_i']) or ids[j]!=int(r['archive_j']) or (i,j) in seen):
                raise ArithmeticError('pair identity mismatch')
            seen.add((i,j))
            proof=json.loads(r['proof'])
            if r['stage'].startswith('local'):
                terms=' '.join(','.join(map(str,g))+f':{q}:{v}:'+','.join(map(str,h))
                               for g,q,v,h in proof)
                num,den=verify_terms(x[i],x[j],dhi,terms)
            else:
                num,den=verify_whole(x[i],x[j],dhi,proof)
            ok=5*num<4*den
            if (num,den,int(ok))!=tuple(int(r[k]) for k in ('numerator','denominator','strictly_below')):
                raise ArithmeticError('recomputed rational upper does not match')
            hits+=ok
    return len(seen),hits


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    count,hits=replay(args.file,args.archive)
    print(f'verified {count} R2454 source certificates; {hits} strictly below 0.8')
