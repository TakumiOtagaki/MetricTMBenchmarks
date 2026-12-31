"""Attainable score floors from aligning a site or an optimal two-site segment.

The one- and two-anchor means use averages over rotations. The maximum score
over that rotation family is at least its mean. The formulas are in anchor_lower.md.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from numba import njit

from benchmarks.test_split import rna_scale


@njit(cache=True)
def _bounds(x,y,d,all_axes,axis_limit):
    n=len(x)
    lengths=np.zeros((2,n,n))
    for i in range(n):
        for j in range(i):
            for k,z in enumerate((x,y)):
                r=0.
                for h in range(3): r+=(z[i,h]-z[j,h])**2
                lengths[k,i,j]=lengths[k,j,i]=np.sqrt(r)/d
    single=0.
    for i in range(n):
        mean=0.
        for j in range(n):
            a,b=lengths[0,i,j],lengths[1,i,j]
            c=1+(a-b)**2
            if a*b==0: mean+=1/c
            else: mean+=np.log1p(4*a*b/c)/(4*a*b)
        single=max(single,mean/n)
    two=single if n==1 else 0.
    twist=0.
    # For the optional capped calculation, long axes with well-matched lengths
    # come first. The bound is valid for any predetermined or adaptive subset.
    ranks=np.full(n*(n-1)//2,np.inf); ii=np.empty(len(ranks),np.int64);jj=ii.copy()
    h=0
    for i in range(n):
        for j in range(i):
            a,b=lengths[0,i,j],lengths[1,i,j]
            s=abs(a-b)
            if s<=2/np.sqrt(3.): w=2*s*s/(4+s*s)
            else: w=(3-np.sqrt(1+4/s**2))/2
            two=max(two,(2-w)/n)
            ii[h]=i;jj[h]=j
            if min(a,b)>0: ranks[h]=(1+s)/min(a,b)
            h+=1
    for at in np.argsort(ranks)[:len(ranks) if all_axes else axis_limit]:
        i,j=ii[at],jj[at]
        a,b=lengths[0,i,j],lengths[1,i,j]
        if min(a,b)<=0: continue
        s=abs(a-b);u=s/2
        if s>2/np.sqrt(3.):
            p=2/(s*s+2+s*np.hypot(s,2.))
            u=2*p/(s+np.sqrt(max(0.,s*s-4*p)))
        for side in range(1 if u==s/2 else 2):
            delta=-np.sign(a-b)*(u if side==0 else s-u)
            total=0.
            for k in range(n):
                ax=(lengths[0,i,k]**2+a*a-lengths[0,j,k]**2)/(2*a)
                ay=(lengths[1,i,k]**2+b*b-lengths[1,j,k]**2)/(2*b)
                rx=np.sqrt(max(0.,lengths[0,i,k]**2-ax*ax))
                ry=np.sqrt(max(0.,lengths[1,i,k]**2-ay*ay))
                c=1+(ax-ay+delta)**2
                total+=1/np.sqrt((c+(rx-ry)**2)*(c+(rx+ry)**2))
            twist=max(twist,total/n)
    return 1/n,two,single,max(twist,two)


def main():
    from benchmarks.fractional_pilot import groups
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('cache','native_npz','output'): p.add_argument(field,type=Path)
    args=p.parse_args()
    with args.output.open('x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('target i length one_site two_site rotation_mean twist16 twist_all_short'.split())
        for target,models in sorted(groups().items()):
            with np.load(args.native_npz) as stored:
                ref=stored[target]
            y=np.round(ref,3);L=len(y);d=rna_scale(L)
            for i,row in enumerate(models):
                x=np.round(np.load(args.cache/(row['sha256']+'.npy')),3)
                values=_bounds(x,y,d,False,16)
                all_short=_bounds(x,y,d,True,16)[3] if L<=40 else ''
                w.writerow([target,i,L,*values,all_short])
            out.flush()


if __name__=='__main__': main()
