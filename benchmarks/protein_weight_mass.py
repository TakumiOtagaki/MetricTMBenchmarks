"""Contract weighted-Kabsch rotation and translation ranges with a cutoff-implied weight mass."""
import argparse
import csv
import gzip
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.stationary_cover import source_lattice,rotate_grid
from benchmarks.protein_score_transfer import read_prior
from benchmarks.external_protein_graph import CUTS,bracket
from benchmarks.fractional_positive_audit import fit_rt,d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.rigid_quadratic import determinant,weighted_floor

K=4096

def up_root(v):
    v=int(v);r=isqrt(v);return r+(r*r<v)

def divide_up(a,b):return -((-a)//b)

def trim(vals,order,cap,excess):
    total=0
    for i in order:
        v=vals[i]
        if v<=0 or cap<=0:break
        take=min(cap,excess[i]);total+=v*take;cap-=take
    return total

def linear_range(v,order,w,excess,cap):
    base=sum(a*b for a,b in zip(w,v))
    return (base-trim(v,reversed(order),cap,excess),
            base+trim([-x for x in v],order,cap,excess))

def min_mean(v,order,lower,excess,mass):
    total=sum(lower);num=sum(a*b for a,b in zip(v,lower))
    for i in order:
        extra=excess[i]
        if total<mass:
            take=min(extra,mass-total);total+=take;num+=take*v[i];extra-=take
        if total>=mass:
            if v[i]*total>=num:break
            total+=extra;num+=extra*v[i]
    if total<mass or not total:raise ValueError('inconsistent weight mass')
    return num//total

def means(A,orders,low,extra,mass,error):
    out=[]
    for v,order in zip(A,orders):
        out.append((min_mean(v,order,low,extra,mass)-error,
                   -min_mean([-x for x in v],reversed(order),low,extra,mass)+error))
    return out

def mul_interval(a,b):
    y=[u*v for u in a for v in b];return min(y),max(y)

def eigen_floor(A):
    I=np.eye(3,dtype=object);mag=max(1,int(np.max(np.abs(A))))
    candidate=int(np.linalg.eigvalsh(np.asarray(A,dtype=float))[0]);step=max(1,mag//10**13)
    while True:
        shifted=A-candidate*I
        if all(determinant(shifted[:k,:k])>0 for k in range(1,4)):return candidate
        candidate-=step;step*=2

def rows(A):return [[int(v) for v in col] for col in A.T]

def orders(A):return [sorted(range(len(v)),key=v.__getitem__) for v in A]

class WeightMass:
    def __init__(self,x,y,dlo,dhi):
        self.x,self.y=x,y;self.L=len(x);self.dlo,self.dhi=dlo,dhi
        x=x.astype(object);y=y.astype(object);e=y-x
        self.p=rows(x);self.e=rows(e);self.c=rows(y)
        self.torque=rows(np.cross(x,y));self.tt=orders(self.torque)
        self.po,self.eo,self.co=orders(self.p),orders(self.e),orders(self.c)
        # Each source-coordinate vector lies within one tick of its grid point.
        I=np.eye(3,dtype=object);G=[];self.neg=[];self.pos=[];self.err=[]
        for u,v in zip(x,y):
            dot=int(u@v);su,sv=int(u@u),int(v@v);prod=up_root(su*sv)
            G.append(2*dot*I-np.outer(u,v)-np.outer(v,u))
            self.neg.append(dot-prod);self.pos.append(dot+prod)
            self.err.append(up_root(su)+up_root(sv)+1)
        self.G=np.array(G,dtype=object).reshape((self.L,9))
        self.pos_ord=sorted(range(self.L),key=self.pos.__getitem__,reverse=True)
        self.n=range(self.L)

    def query(self,tau,rounds=45,history=None):
        L=self.L
        low=[0]*L;high=[K]*L
        d2=self.dhi**2;dl2=self.dlo**2
        total=K*L*tau
        for step in range(rounds):
            if sum(high)*tau.denominator<tau.numerator*K*L:return True,step,'score'
            a=[v*v for v in low];b=[v*v for v in high];ex=[u-v for u,v in zip(b,a)]
            v=round(K*tau)
            mass=max(sum(a),int(2*v*total-L*v*v+sum(max(0,l-v,v-h)**2 for l,h in zip(low,high))))
            cap=sum(b)-mass
            if cap<0:return True,step,'mass'
            if mass<=0:return False,step,'empty_mass'
            if step and (step<=3 or step%3==0):
                weights=np.array([l*h for l,h in zip(low,high)],dtype=np.int64)
                budget=L*(1-tau)*K*K*d2
                intercept=d2*sum((K-l)*(K-h) for l,h in zip(low,high))
                val=intercept+weighted_floor(self.x,self.y,weights)
                if history is not None:history.append((step,float(1-Fraction(val,L*K*K*d2)),sum(h-l for h,l in zip(high,low))/(L*K)))
                if val>budget:return True,step,'weighted_sse'
            mp=means(self.p,self.po,a,ex,mass,1);mc=means(self.c,self.co,a,ex,mass,1)
            me=means(self.e,self.eo,a,ex,mass,2)
            pc_norm=up_root(sum(max(abs(l),abs(h))**2 for l,h in mp))*up_root(sum(max(abs(l),abs(h))**2 for l,h in mc))
            upper_mass=sum(b);err=sum(u*v for u,v in zip(b,self.err))
            low_mat=(np.array(a,dtype=object)@self.G).reshape(3,3)
            hi_mat=(np.array(b,dtype=object)@self.G).reshape(3,3)
            gap=max(eigen_floor(low_mat)+sum(u*v for u,v in zip(ex,self.neg)),
                    eigen_floor(hi_mat)-trim(self.pos,self.pos_ord,cap,ex))-2*upper_mass*pc_norm-4*err
            if gap<=0:return False,step,'rotation_gap'
            sides=[]
            for k in range(3):
                l,h=linear_range(self.torque[k],self.tt[k],b,ex,cap)
                p0=mul_interval(mp[(k+1)%3],me[(k+2)%3]);p1=mul_interval(mp[(k+2)%3],me[(k+1)%3])
                c0,c1=p0[0]-p1[1],p0[1]-p1[0]
                # W varies in [mass,upper_mass], including both endpoints.
                cen=mul_interval((c0,c1),(mass,upper_mass))
                sides.append(max(abs(l-cen[1]),abs(h-cen[0]))+err)
            torque=up_root(sum(v*v for v in sides));changed=False
            for i in self.n:
                erlo=0;erhi=0;pr=0
                for k in range(3):
                    x=self.p[k][i];e=self.e[k][i]
                    pr+=max(abs(x-mp[k][0]),abs(x-mp[k][1]))**2
                    lo=e-me[k][1];hi=e-me[k][0]
                    erlo+=max(0,lo,-hi)**2;erhi+=max(abs(lo),abs(hi))**2
                shift=divide_up(2*min(torque,gap)*(up_root(pr)+1),gap)+2
                lrad=max(0,isqrt(erlo)-shift);hrad=up_root(erhi)+shift
                l=max(low[i],K*dl2//(dl2+hrad*hrad))
                h=min(high[i],divide_up(K*d2,d2+lrad*lrad))
                if l>h:return True,step+1,'empty_interval'
                changed |= l>low[i] or h<high[i];low[i],high[i]=l,h
            if not changed:break
        if sum(high)<total:return True,step+1,'score'
        weights=np.array([l*h for l,h in zip(low,high)],dtype=np.int64)
        intercept=d2*sum((K-l)*(K-h) for l,h in zip(low,high))
        ok=intercept+weighted_floor(self.x,self.y,weights)>L*(1-tau)*K*K*d2
        return ok,step+1,'weighted_sse' if ok else 'open'


class Pool:
    def __init__(self,z,scale=100000):
        self.x=z['coords'];self.center,self.lat=source_lattice(z['decimals']);self.L=self.x.shape[1]
        self.scale=scale;self.lo=d_lower(self.L,True,self.scale);self.hi=scale_upper(self.L,True,self.scale)
        self.d=(self.lo+self.hi)/(2*self.scale)
        self.y=[rotate_grid(m,self.lat,np.eye(3),self.scale) for m in self.center]
    def prepare(self,i,j):
        x=self.x[i:i+1];y=self.x[j:j+1];w=np.ones((1,self.L,1))
        for _ in range(14):
            r,t,p=fit_rt(x,y,w);w=(1+np.sum((p-y)**2,axis=2)/self.d**2)[:,:,None]**-2
        g=rotate_grid(self.center[i],self.lat,r[0],self.scale)
        return WeightMass(g,self.y[j],self.lo,self.hi)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--limit',type=int,default=10**8);p.add_argument('--previous',type=Path,nargs='*',default=[])
    p.add_argument('--cuts',nargs='+',type=int,default=CUTS)
    a=p.parse_args();pool=Pool(np.load(a.source));rows=bracket(a.base.with_suffix('.brackets.csv.gz'))
    previous={}
    for r in read_prior(a.previous):
        if r['excluded']=='1':
            key=int(r['i']),int(r['j']);v=int(r['cutoff_ticks']) if 'cutoff_ticks' in r else int(r['cutoff'])*10000-1
            previous[key]=min(previous.get(key,10**6+1),v)
    with gzip.open(a.out,'xt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('i j cutoff_ticks excluded rounds reason seconds work_limit'.split());pairs=0
        order=np.random.default_rng(70123).permutation(len(rows))
        for k in order:
            r=rows[k];i,j=int(r['i']),int(r['j']);lo=Fraction(int(r['lower_num']),int(r['lower_den']));hi=Fraction(int(r['upper_num']),int(r['upper_den']))
            cuts=[t for t in a.cuts if lo<Fraction(t,100)<=hi and previous.get((i,j),10**6+1)>=t*10000]
            if not cuts:continue
            clock=perf_counter();model=pool.prepare(i,j)
            for t in cuts:
                ticks=t*10000-1;flag,step,reason=model.query(Fraction(ticks,10**6))
                w.writerow([i,j,ticks,int(flag),step,reason,perf_counter()-clock,0]);clock=perf_counter()
                if flag:break
            f.flush();pairs+=1
            if pairs>=a.limit:break
if __name__=='__main__':main()
