"""Replay sorted-prefix exclusions or converse witnesses against R2454 source coordinates."""
import argparse
import csv
from fractions import Fraction
import gzip
import json
from math import isqrt
from pathlib import Path
from scipy.optimize import linprog
from time import perf_counter

import numpy as np

from benchmarks.full_trimmed_audit import block_table,full_threshold,split_source_curve,strengthen
from benchmarks.full_trimmed_curve import full_curve
from benchmarks.prefix_branch import classify
from benchmarks.trimmed_envelope_audit import horn_from_sums
from benchmarks.trimmed_whole_audit import compact_sums


def ceil_sqrt(n):
    root=isqrt(n)
    return root+int(root*root!=n)


def prefix_exclusion(x,y,d,e,seed,proof=None):
    n=len(x)
    stats=compact_sums(x,y)
    rng=np.random.default_rng(seed)
    blocks=[]
    stored=[]
    for p in range(3):
        ids=([g.tolist() for g in np.array_split(rng.permutation(n),2)] if proof is None
             else [q[0] for q in proof[0][p]])
        if len(ids)!=2 or sorted(ids[0]+ids[1])!=list(range(n)):
            raise ArithmeticError('invalid block partition')
        parts=[]
        saved=[]
        for side,ix in enumerate(ids):
            table=block_table(stats,ix,None if proof is None else proof[0][p][side][1])
            parts.append((ix,table))
            saved.append([ix,table[2].tolist()])
        blocks.append(parts)
        stored.append(saved)
    ec=split_source_curve(blocks,n)
    requested=([[k,max(0,int(e[k]*d*d))] for k in range(2,n+1)] if proof is None
               else proof[1])
    if sorted(k for k,_ in requested)!=list(range(2,n+1)):
        raise ValueError('expected every trimmed cardinality')
    full=[]
    for k,v in requested:
        if not 0<=v<2**61:
            raise ValueError('invalid SSE numerator')
        v,_=full_threshold(blocks,k,v,proof is None)
        full.append([k,v])
        ec=strengthen(ec,k,v)
    status,nodes,_=classify(ec,d*d,200000)
    return status,nodes,[stored,full]


def linear_witness(curve,den,seed):
    # Candidate proposals only. The final vector is checked with integers.
    n=len(curve)-1
    prefix=-np.tril(np.ones((n,n)))
    order=np.eye(n)[:-1]-np.eye(n)[1:]
    A=np.vstack([prefix,order])
    b=np.r_[-np.asarray(curve[1:])/den,np.zeros(n-1)]
    rng=np.random.default_rng(seed)
    for rep in range(128):
        z=(np.arange(n)/n if rep==0 else np.sort(np.exp(rng.normal(-1,2,n))))
        for _ in range(6):
            fit=linprog((1+z)**(-2),A_ub=A,b_ub=b,bounds=(0,None),method='highs',options={'threads':1})
            if not fit.success:
                break
            values=[]
            cumulative=0
            for k,v in enumerate(fit.x,1):
                w=max(0,int(np.ceil(v*den)),values[-1] if values else 0,curve[k]-cumulative)
                values.append(w)
                cumulative+=w
            if 5*sum(Fraction(v,den+v) for v in values)<=n:
                return values
            if np.max(abs(z-fit.x))<1e-11:
                break
            z=fit.x
    return []


def prefix_converse(x,y,d,seed,proof=None):
    n=len(x)
    stats=compact_sums(x,y)
    if proof is None:
        e,_,_,_,groups=full_curve(x/d,y/d,seed,return_indices=True)
        requested=[[groups[k],max(0,int(e[k]*d*d)+1)] for k in range(2,n+1)]
    else:
        requested=proof[0]
    if len(requested)!=n-1:
        raise ValueError('missing a retained-size upper estimate')
    curve=[0,0]
    certified=[]
    for k,(sites,limit) in enumerate(requested,2):
        if len(set(sites))!=k or len(sites)!=k or min(sites)<0 or max(sites)>=n or limit<0:
            raise ArithmeticError('invalid concrete subset')
        sums=stats[sites].sum(axis=0)
        # Non-positive-definiteness means that the LEAST proper SSE on
        # this concrete subset is at most the claimed limit.
        while horn_from_sums(sums,k,limit):
            if proof is not None:
                raise ArithmeticError('claimed concrete-subset upper SSE fails')
            limit+=max(1,limit//10**8)
        certified.append([sites,limit])
        curve.append((ceil_sqrt(limit)+ceil_sqrt(3*k))**2)
    for k in range(1,n+1):
        curve[k]=max(curve[k-1],curve[k])
    if proof is None:
        status,nodes,witness=classify(curve,d*d,1024)
        if not witness:
            witness=linear_witness(curve,d*d,seed)
            if witness:
                status="feasible"
    else:
        witness=list(map(Fraction,proof[1]))
        status,nodes=('feasible' if witness else 'no_witness'),0
    if status=='feasible':
        if len(witness)!=n or min(witness)<0 or any(a>b for a,b in zip(witness,witness[1:])):
            raise ArithmeticError('invalid sorted residual vector')
        if any(sum(witness[:k])<curve[k] for k in range(1,n+1)):
            raise ArithmeticError('sorted residual prefixes fail the upper SSE control')
        if 5*sum(Fraction(z,d*d+z) for z in witness)>n:
            raise ArithmeticError('residual vector exceeds the loss budget')
    return ('feasible' if witness else 'no_witness'),nodes,[certified,list(map(str,witness))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('curves',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    csv.field_size_limit(4*1024*1024)
    with np.load(args.source) as z:
        coords=z['grid']; names=z['model_id']; units=int(z['units'])
        if str(z['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('R2454 source mismatch')
    assert units==300000
    d=3*units//5
    with gzip.open(args.curves,'rt') as handle:
        curves={(int(r['i']),int(r['j'])):np.fromstring(r['curve'],sep=' ') for r in csv.DictReader(handle)}
    with gzip.open(args.input,'rt') as handle,gzip.open(args.out,'xt',newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['i','j','archive_i','archive_j','mode','status','nodes','seconds','proof'])
        for r in csv.DictReader(handle):
            if not args.verify and float(r['prior_upper'])<.8:
                continue
            i,j=int(r['i']),int(r['j'])
            if names[i]!=int(r['archive_i']) or names[j]!=int(r['archive_j']):
                raise ValueError('source model rotation or sampling mismatch')
            mode=r['mode'] if args.verify else ('lower' if r['status']=='reject' else 'upper')
            proof=json.loads(r['proof']) if args.verify else None
            tick=perf_counter()
            key=71+i*1009+j
            if mode=='lower':
                status,nodes,saved=prefix_exclusion(coords[i],coords[j],d,curves[i,j],key,proof)
            else:
                status,nodes,saved=prefix_converse(coords[i],coords[j],d,key,proof)
            if args.verify and status!=r['status']:
                raise ArithmeticError('source replay disagrees')
            writer.writerow([i,j,names[i],names[j],mode,status,nodes,perf_counter()-tick,
                             '' if args.verify else json.dumps(saved,separators=(',',':'))])
            out.flush()


if __name__=='__main__':
    main()
