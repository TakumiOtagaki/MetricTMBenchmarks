"""Integer certificates for selected cardinalities of the complete trimmed-SSE metric."""
import argparse
import csv
import gzip
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_audit import UNIT
from benchmarks.full_trimmed_curve import sorted_sum_candidates
from benchmarks.trimmed_envelope import subset_sse
from benchmarks.trimmed_envelope_audit import horn_from_sums,integer_group_loss
from benchmarks.trimmed_whole_audit import compact_sums,convolution,lowered_sse


def block_table(stats,ids,stored=None):
    m=len(ids)
    count=2**m
    total=np.zeros((count,stats.shape[1]),dtype=stats.dtype)
    size=np.zeros(count,dtype=int)
    for b in range(m):
        step=2**b
        total[step:2*step]=total[:step]+stats[ids[b]]
        size[step:2*step]=size[:step]+1
    if stored is None:
        proposed=np.zeros(count,dtype=np.int64)
        valid=size>=2
        approx=subset_sse(total[valid].astype(float),size[valid])[0]
        if not np.isfinite(approx).all() or np.max(approx,initial=0)>=2**61:
            raise ValueError('subset SSE outside the checked integer table range')
        proposed[valid]=approx.astype(np.int64)
    else:
        if len(stored)!=count or min(stored)<0 or max(stored)>=2**61:
            raise ValueError('invalid stored half-subset SSE')
        proposed=np.array(stored,dtype=np.int64)
    for b in np.flatnonzero(proposed):
        val=int(proposed[b])
        while val and not horn_from_sums(total[b],int(size[b]),val):
            if stored is not None:
                raise ArithmeticError('stored half-subset SSE failed')
            val=max(0,val-max(1,val//10**8))
        proposed[b]=val
    return size,total,proposed


def remap(ids,new):
    lut={site:i for i,site in enumerate(new)}
    bits=[(1<<lut[v]) if v in lut else 0 for v in ids]
    out=np.zeros(2**len(ids),dtype=np.int32)
    for b,tag in enumerate(bits):
        step=2**b
        out[step:2*step]=out[:step]+tag
    return out


def full_threshold(parts,k,value,allow_lowering):
    (ids_a,(size_a,stats_a,low_a)),(ids_b,(size_b,stats_b,low_b))=parts[0]
    other=[]
    for (p,(_,_,ep)),(q,(_,_,eq)) in parts[1:]:
        other.append((remap(ids_a,p),remap(ids_b,p),remap(ids_a,q),remap(ids_b,q),ep,eq))
    checked=0
    for ca in range(0,len(ids_a)+1):
        cb=k-ca
        if not 0<=cb<=len(ids_b):
            continue
        A=np.flatnonzero(size_a==ca)
        B=np.flatnonzero(size_b==cb)
        B=B[np.argsort(low_b[B],kind='stable')]
        for ia,ib in sorted_sum_candidates(A,B,low_a,low_b,value):
            for ap,bp,aq,bq,ep,eq in other:
                mask=ep[ap[ia]|bp[ib]]+eq[aq[ia]|bq[ib]]<value
                ia,ib=ia[mask],ib[mask]
            for i,j in zip(ia,ib):
                checked+=1
                while value and not horn_from_sums(stats_a[i]+stats_b[j],k,value):
                    if not allow_lowering:
                        raise ArithmeticError('stored complete-subset SSE threshold failed')
                    value=max(0,value-max(1,value//10**8))
    return value,checked


def split_source_curve(parts,n):
    curve=[0]*(n+1)
    for pair in parts:
        blocks=[]
        for _,(size,_,low) in pair:
            block=[lowered_sse(int(low[size==k].min()),k) for k in range(int(size.max())+1)]
            blocks.append(block)
        curve=list(map(max,curve,convolution(*blocks)))
    return curve


def strengthen(curve,k,v):
    new=curve.copy()
    base=lowered_sse(v,k)
    for j in range(k,len(curve)):
        new[j]=max(new[j],j*base//k)
    return new


def verify_one(x,y,dhi,float_curve,seed,stored=None):
    n=len(x)
    stats=compact_sums(x,y)
    rng=np.random.default_rng(seed)
    if stored is not None and (len(stored)!=2 or not stored[0]):
        raise ValueError("missing partition proof")
    parts=[];proof=[]
    for p in range(3 if stored is None else len(stored[0])):
        if stored is None:
            ids=[v.tolist() for v in np.array_split(rng.permutation(n),2)]
        else:
            ids=[s[0] for s in stored[0][p]]
        if len(ids)!=2 or sorted(ids[0]+ids[1])!=list(range(n)):
            raise ArithmeticError('invalid block partition')
        ts=[];saved=[]
        for j,block in enumerate(ids):
            t=block_table(stats,block,None if stored is None else stored[0][p][j][1])
            ts.append((block,t))
            saved.append([block,t[2].tolist()])
        parts.append(ts);proof.append(saved)
    curve=split_source_curve(parts,n)
    den=n*UNIT
    if stored is None:
        remaining={k:max(0,int(float_curve[k]*dhi*dhi)) for k in range(2,n+1)}
    else:
        remaining=dict(stored[1])
        if len(remaining)!=len(stored[1]) or any(not 2<=k<=n or not 0<=v<2**61 for k,v in remaining.items()):
            raise ValueError('invalid cardinality proof')
    full=[];count=0
    while remaining:
        loss=integer_group_loss(curve,dhi*dhi)
        if stored is None and 5*(den-loss)<4*den:
            break
        if stored is None:
            # Cheap cardinalities first when two predicted gains are similar.
            def merit(k):
                future=integer_group_loss(strengthen(curve,k,remaining[k]),dhi*dhi)
                return (future-loss+1)/np.sqrt(comb(n,k))
            k=max(remaining,key=merit)
        else:
            k=next(iter(remaining))
        v,checked=full_threshold(parts,k,remaining.pop(k),stored is None)
        full.append((k,v));count+=checked
        curve=strengthen(curve,k,v)
    return den-integer_group_loss(curve,dhi*dhi),den,count,[proof,full]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('grid',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    csv.field_size_limit(4*1024*1024)
    with np.load(args.grid) as arc:
        coords=arc['grid'];names=arc['model_id'];dhi=(3*int(arc['units'])+4)//5
        if str(arc['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('unexpected source archive')
    with gzip.open(args.input,'rt') as f,gzip.open(args.out,'xt',newline='') as out:
        wr=csv.writer(out,lineterminator='\n')
        wr.writerow(['i','j','archive_i','archive_j','numerator','denominator','strictly_below',
                     'full_horn_tests','seconds','proof'])
        for r in csv.DictReader(f):
            if not args.verify and float(r['upper'])>=.8:
                continue
            i,j=int(r['i']),int(r['j'])
            if names[i]!=int(r['archive_i']) or names[j]!=int(r['archive_j']):
                raise ValueError('source ID mismatch')
            start=perf_counter()
            original=json.loads(r['proof']) if args.verify else None
            e=None if args.verify else np.fromstring(r['curve'],sep=' ')
            num,den,tests,saved=verify_one(coords[i],coords[j],dhi,e,71+i*1009+j,original)
            good=5*num<4*den
            if args.verify and (num,den,int(good))!=tuple(int(r[k]) for k in ('numerator','denominator','strictly_below')):
                raise ArithmeticError('stored ratio mismatch')
            wr.writerow([i,j,names[i],names[j],num,den,int(good),tests,perf_counter()-start,
                         json.dumps(saved,separators=(',',':')) if not args.verify else ''])
            out.flush()


if __name__=='__main__':
    main()
