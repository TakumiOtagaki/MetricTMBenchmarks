"""Transfer score bounds between fixed-correspondence protein pairs using verified registrations."""
import argparse
import csv
import gzip
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from benchmarks.external_protein_graph import CUTS, PairCover, bracket, groups_for
from benchmarks.fractional_positive_audit import GRID,QUAT,d_lower,placed
from benchmarks.fractional_quantized import floor_root

P=10**6
S=1024


def ceil_div(a,b):return -((-a)//b)


def profile_table():
    # At a normalized displacement A/S the worst score change is attained
    # between residual radii t and t+A/S. Bracket the unique maximizing t
    # using the derivative of 4bm / ((1+(m-b)^2)(1+(m+b)^2)).
    out=np.full(32*S+1,P,np.int64);out[0]=0
    for a in range(1,len(out)-1):
        lo,hi=0,S
        while hi-lo>1:
            mid=(lo+hi)//2;u=2*mid+a
            deriv=3*u**4+2*(4*S*S-a*a)*u*u-(4*S*S+a*a)**2
            if deriv>=0:hi=mid
            else:lo=mid
        v=S*S+lo*lo;w=S*S+(hi+a)**2
        out[a]=ceil_div(P*S*S*(w-v),v*w)
    return out


@njit(cache=True)
def motion_cost(x,y,q,t,d,lookup):
    v=placed(x,q,t);total=0
    for i in range(len(x)):
        dx,dy,dz=v[i]-y[i]
        rad=floor_root(dx*dx+dy*dy+dz*dz)+5
        a=(rad*S+d-1)//d
        total+=lookup[min(a,len(lookup)-1)]
    return (total+len(x)-1)//len(x)


def sqrt_floor(a):
    ans=np.sqrt(a).astype(np.int64)
    return ans-(ans*ans>a)+((ans+1)**2<=a)


def distance_lower(score_upper):
    return sqrt_floor((P-score_upper)*P)


def distance_upper(score_lower):
    rad=(P-score_lower)*P;root=sqrt_floor(rad)
    return root+(root*root<rad)


def shortest(upper):
    upper=upper.copy()
    for k in range(len(upper)):upper=np.minimum(upper,upper[:,k,None]+upper[None,k,:])
    return upper


def maximum_extension(base,cost):
    # max_ab (base[a,b] - cost[i,a] - cost[b,j]) in two max-plus products.
    tmp=base.copy()
    for k in range(len(base)):tmp=np.maximum(tmp,base[k,None,:]-cost[:,k,None])
    ans=tmp.copy()
    for k in range(len(base)):ans=np.maximum(ans,tmp[:,k,None]-cost[k,None,:])
    return ans


def prepare(z,base):
    rows=bracket(base.with_suffix('.brackets.csv.gz'));groups=groups_for(z)
    reps=np.array([g[0] for g in groups]);index={int(v):k for k,v in enumerate(reps)}
    g=z['coarse'];d=d_lower(g.shape[1],True,GRID)
    n=len(reps);low=np.eye(n,dtype=np.int64)*P;upper=np.full((n,n),P,np.int64)
    cost=np.zeros((n,n),np.int64);lut=profile_table();mult=np.zeros_like(cost)
    for row in rows:
        i,j=int(row['i']),int(row['j']);u,v=index[i],index[j]
        q=np.array([int(row[key]) for key in ('qx','qy','qz','qw')])
        t=np.array([int(row[key]) for key in ('tx','ty','tz')])
        if int(row['cells'])!=GRID:
            q=np.rint(QUAT*q/np.linalg.norm(q)).astype(np.int64)
            t=np.rint(t*(GRID/int(row['cells']))).astype(np.int64)
        cost[u,v]=cost[v,u]=motion_cost(g[i],g[j],q,t,d,lut)
        low[u,v]=low[v,u]=P*int(row['lower_num'])//int(row['lower_den'])
        upper[u,v]=upper[v,u]=ceil_div(P*int(row['upper_num']),int(row['upper_den']))
        mult[u,v]=mult[v,u]=int(row['multiplicity'])
    return reps,index,low,upper,shortest(cost),shortest(distance_upper(low)),mult


def initial(low,upper,cost,du,kind):
    lo,hi=low.copy(),upper.copy()
    if kind in ('both','score'):
        lo=np.maximum(lo,maximum_extension(low,cost))
        hi=np.minimum(hi,-maximum_extension(-upper,cost))
    if kind in ('both','metric'):
        lo=np.maximum(lo,P-(du*du+P-1)//P)
        dl=np.maximum(0,maximum_extension(distance_lower(upper),du))
        hi=np.minimum(hi,P-dl*dl//P)
    if np.any(lo>hi):raise ArithmeticError('contradictory propagated bounds')
    return lo,hi


def add_upper(hi,cost,du,i,j,cut,kind):
    if kind in ('both','score'):
        radii=np.minimum(cost[:,i,None]+cost[j,None,:],cost[:,j,None]+cost[i,None,:])
        hi=np.minimum(hi,cut+radii)
    if kind in ('both','metric'):
        dl=isqrt((P-cut)*P)
        radii=np.minimum(du[:,i,None]+du[j,None,:],du[:,j,None]+du[i,None,:])
        lower=np.maximum(0,dl-radii);hi=np.minimum(hi,P-lower*lower//P)
    hi[i,j]=hi[j,i]=min(hi[i,j],cut)
    return hi


def read_prior(paths):
    out=[]
    for p in paths:
        with gzip.open(p,'rt') as f:out.extend(csv.DictReader(f))
    return out


def sweep(z,base,library,output,nodes,depth,limit,prior,advance,cutoffs):
    if (base.parent/'closed_sweeps.txt').exists():
        raise SystemExit('This output directory is closed to new sweeps. Use a new output directory.')
    t0=perf_counter()
    reps,idx,lower,upper,cost,du,mult=prepare(z,base)
    lo,hi=initial(lower,upper,cost,du,'both')
    seen={}
    def record(i,j,cut,status,cap):
        nonlocal hi
        if status:hi=add_upper(hi,cost,du,i,j,cut,'both')
        seen[i,j,cut]=max(seen.get((i,j,cut),0),cap)
    for r in read_prior(prior):
        i,j=idx[int(r['i'])],idx[int(r['j'])]
        record(i,j,int(r['cutoff_ticks']),int(r['excluded']),int(r['work_limit']))
    solver=PairCover(z,library)
    # The fixed permutation prevents an early stopping budget from processing
    # one predictor's files before reaching the others in archive order.
    ii,jj=np.triu_indices(len(reps),1)
    order=np.random.default_rng(70123).permutation(len(ii))
    tick=perf_counter();queries=0;processed=0
    cuts=[c*10000 for c in cutoffs]
    with gzip.open(output,'xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('i j cutoff_ticks excluded rotations translations depth seconds work_limit translation_depth'.split())
        for k in order:
            i,j=ii[k],jj[k]
            uncertain=[c for c in cuts if lo[i,j]<c<=hi[i,j]]
            if not uncertain:continue
            # A small strict margin preserves threshold equality on replay.
            # One query closer to the incumbent can tighten bounds for neighbors.
            trial=[min(uncertain[0]-1,max(100000,lower[i,j]+advance))] if advance else []
            trial+= [c-1 for c in uncertain]
            trial=list(dict.fromkeys(c for c in trial if seen.get((i,j,c),0)<nodes))
            if not trial:continue
            timer=perf_counter();prepared=solver.prepare(reps[i],reps[j]);processed+=1
            for c in trial:
                if c>=hi[i,j]:continue
                flag,stats=solver.query(prepared,Fraction(int(c),P),nodes,depth)
                w.writerow([reps[i],reps[j],c,flag,*stats[[0,1,3]],perf_counter()-timer,nodes,depth])
                record(i,j,c,flag,nodes);queries+=1;timer=perf_counter()
                if flag:break
            f.flush()
            if processed>=limit:break
    with Path(str(output)+'.time').open('x') as f:
        f.write('prep_seconds,sweep_seconds,processed_pairs,queries\n')
        f.write(f'{tick-t0},{perf_counter()-tick},{processed},{queries}\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('base',type=Path);p.add_argument('library',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--nodes',type=int,default=1500);p.add_argument('--depth',type=int,default=18);p.add_argument('--limit',type=int,default=10**8)
    p.add_argument('--previous',type=Path,nargs='*',default=[]);p.add_argument('--advance',type=int,default=14000);p.add_argument('--cuts',nargs='+',type=int,default=CUTS)
    a=p.parse_args();sweep(np.load(a.cache),a.base,a.library,a.output,a.nodes,a.depth,a.limit,a.previous,a.advance,a.cuts)

if __name__=='__main__':main()
