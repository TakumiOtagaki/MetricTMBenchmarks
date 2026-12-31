"""Find verifiable feasible vectors in the all-edge residual relaxation."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.spatial.distance import squareform

from benchmarks.certificate_audit import int_length, scale_interval
from benchmarks.residual_layers import _loss


@njit(cache=True)
def _repair(gaps,r):
    n=len(r)
    add=np.zeros(n)
    for i in range(n):
        for j in range(i):
            short=max(0.,gaps[i,j]-r[i]-r[j])*.5
            add[i]=max(short,add[i])
            add[j]=max(short,add[j])
    return r+add


@njit(cache=True)
def _quadratic_cover(gaps,inv_w,sweeps):
    n=len(gaps)
    dual=np.zeros((n,n))
    r=np.zeros(n)
    for step in range(sweeps):
        largest=0.
        for k in range(n):
            i=k if step%2==0 else n-1-k
            for jj in range(i):
                j=jj if step%2==0 else i-1-jj
                value=max(0.,dual[i,j]+(gaps[i,j]-r[i]-r[j])/(inv_w[i]+inv_w[j]))
                change=value-dual[i,j]
                dual[i,j]=value
                r[i]+=change*inv_w[i]
                r[j]+=change*inv_w[j]
                largest=max(largest,abs(change)*max(inv_w[i],inv_w[j]))
        if largest<1e-7:
            break
    return _repair(gaps,r)


@njit(cache=True)
def _order_cover(gaps,order):
    n=len(gaps)
    r=np.zeros(n)
    # First sites are cheap to fit; later residuals absorb each existing
    # constraint once. The output is feasible by induction over the order.
    for k in range(n):
        i=order[k]
        for h in range(k):
            j=order[h]
            r[i]=max(r[i],gaps[i,j]-r[j])
    return r


@njit(cache=True)
def sum_losses(r):
    total=0.
    for x in r:
        total+=_loss(x)
    return total


@njit(cache=True)
def relaxation_vector(gaps,orders,tau,iters,sweeps):
    n=len(gaps)
    target=n*(1-tau)
    best=np.zeros(n)
    for i in range(n):
        for j in range(n):
            best[i]=max(best[i],gaps[i,j]*.5)
    value=sum_losses(best)
    for restart in range(len(orders)+1):
        r=best.copy() if restart==0 else _order_cover(gaps,orders[restart-1])
        for it in range(iters+1):
            loss=sum_losses(r)
            if loss<value:
                value=loss
                best=r.copy()
            if value<target-1e-5:
                return best
            if it==iters:
                break
            inv_w=(1+r*r)**2
            new=_quadratic_cover(gaps,inv_w,sweeps)
            after=sum_losses(new)
            if abs(after-loss)<1e-8:
                break
            r=new
    return best


def verify_radii(gaps,r,d):
    # gaps and r are integer upper enclosures in units of 1e-4 angstrom.
    r=np.asarray(r,dtype=np.int64)
    if d<1 or r.ndim!=1 or not len(r) or gaps.shape!=(len(r),len(r)):
        raise ValueError('invalid score scale or radius/gap dimensions')
    if (np.any(r<0) or r.max()>np.iinfo(np.int64).max//2
            or np.any(r[:,None]+r<gaps)):
        raise ValueError('relaxed witness violates a pair constraint')
    den=1000000*len(r)
    num=sum(1000000*int(d)**2//(int(d)**2+int(x)**2) for x in r)
    return num,den


def run(args):
    groups={}
    with gzip.open(args.prior,'rt') as f:
        for r in csv.DictReader(f):
            if r['role']=='open':
                groups.setdefault(r['target'],[]).append(r)
    hashes={}
    manifest=Path('results/test42/manifest.csv')
    with manifest.open() as f:
        for r in csv.DictReader(f):
            if r['status']=='ok':
                hashes.setdefault(r['target'],[]).append(r['sha256'])
    toy=np.array([[0.,1.],[1.,0.]])
    relaxation_vector(toy,np.array([[0,1]]),.8,2,3)
    with gzip.open(args.out,'xt',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['target','i','j','length','scale_lower','score_numerator','denominator',
                         'reaches_cutoff','seconds','radii'])
        for target,rows in sorted(groups.items()):
            distances=[]
            for h in hashes[target]:
                x=np.load(args.decoys/(h+'.grid.npy'))
                a,b=np.triu_indices(len(x),1)
                distances.append(np.array([int_length(v) for v in x[a]-x[b]],dtype=np.int64))
            n=len(x)
            d=scale_interval(n)[0]
            for row in rows:
                i,j=int(row['i']),int(row['j'])
                tick=perf_counter()
                g=squareform(abs(distances[i]-distances[j])+5)
                rng=np.random.default_rng(71+i*1009+j)
                orders=np.stack([rng.permutation(n) for _ in range(args.starts)])
                r=relaxation_vector(g/d,orders,.8,args.iterations,args.sweeps)
                radii=np.ceil(r*d).astype(np.int64)
                # If roundoff left a tiny deficit, raise both sites by a grid unit.
                if np.any(radii[:,None]+radii<g):
                    radii+=np.max(g-radii[:,None]-radii)
                num,den=verify_radii(g,radii,d)
                writer.writerow([target,i,j,n,d,num,den,int(5*num>=4*den),perf_counter()-tick,
                                 ' '.join(map(str,radii))])


def replay(path,cache,prior):
    """Read the emitted radii and independently check all exact pair conditions."""
    from collections import defaultdict
    from math import isqrt
    manifest=Path('results/test42/manifest.csv')
    hashes=defaultdict(list)
    with manifest.open() as f:
        for r in csv.DictReader(f):
            if r['status']=='ok':
                hashes[r['target']].append(r['sha256'])
    with gzip.open(prior,'rt') as f:
        expected={(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f) if r['role']=='open'}
    rows=defaultdict(list)
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f):
            rows[r['target']].append(r)
    seen=set()
    successes=0
    for t,records in rows.items():
        norms=[]
        for sha in hashes[t]:
            coords=np.load(cache/(sha+'.grid.npy')).tolist()
            norms.append([isqrt(sum((a-b)**2 for a,b in zip(coords[j],coords[k])))
                          for j in range(len(coords)) for k in range(j)])
        for row in records:
            i,j=int(row['i']),int(row['j'])
            key=(t,i,j)
            if key in seen or key not in expected:
                raise ValueError('extra or duplicate pair')
            seen.add(key)
            radii=list(map(int,row['radii'].split()))
            length=len(radii)
            d=scale_interval(length)[0]
            if not radii or min(radii)<0 or d!=int(row['scale_lower']) or length!=int(row['length']):
                raise ValueError('invalid witness metadata')
            required=[abs(x-y)+5 for x,y in zip(norms[i],norms[j])]
            actual=[radii[u]+radii[v] for u in range(length) for v in range(u)]
            if len(actual)!=len(required) or any(a<r for a,r in zip(actual,required)):
                raise ArithmeticError('integer edge inequality failed')
            numerator=sum(1000000*d*d//(d*d+r*r) for r in radii)
            denominator=1000000*length
            ok=5*numerator>=4*denominator
            if ([numerator,denominator,int(ok)]!=
                    [int(row[k]) for k in ('score_numerator','denominator','reaches_cutoff')]):
                raise ArithmeticError('integer score or classification mismatch')
            successes+=ok
    if seen!=expected:
        raise ValueError('missing witnesses')
    return len(seen),successes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--prior',type=Path,default=Path('results/extended_study/conditioned8.csv.gz'))
    p.add_argument('--verify',action='store_true',help='replay the existing file without optimization')
    p.add_argument('--starts',type=int,default=3)
    p.add_argument('--iterations',type=int,default=12)
    p.add_argument('--sweeps',type=int,default=35)
    args=p.parse_args()
    if min(args.starts,args.iterations,args.sweeps)<1:
        p.error('positive iteration counts required')
    if args.verify:
        total,hits=replay(args.out,args.decoys,args.prior)
        print(f'verified {total} integer vectors; {hits} reach the cutoff')
    else:
        run(args)


if __name__=='__main__':
    main()
