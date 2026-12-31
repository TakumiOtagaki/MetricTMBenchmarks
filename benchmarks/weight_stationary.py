"""Enclose the weighted-Procrustes fixed point over a box of residue scores."""
from math import isqrt

import numpy as np

from benchmarks.trimmed_whole_audit import compact_sums
from benchmarks.weight_curvature import Q,ceil_div,kernel,pd3,sqrt_up


def reference_frame(x,y,d):
    """An exactly specified proper reference rotation, rounded to the same grid."""
    x,y=np.asarray(x,dtype=object),np.asarray(y,dtype=object)
    stat=compact_sums(x,y).astype(object)
    w=[1]*len(x)
    for _ in range(16):
        W,sx,sy,_,K=kernel(stat,w)
        _,v=np.linalg.eigh(np.asarray(K,dtype=float))
        p=np.rint(v[:,-1]*10**8).astype(np.int64).astype(object)
        P=int(p@p)
        den=W*P
        u=W*x-sx
        cross=np.cross(np.broadcast_to(p[1:],u.shape),u)
        numerator=P*(u+sy)+2*(p[0]*cross+np.cross(np.broadcast_to(p[1:],u.shape),cross))
        rad=numerator-den*y
        base=(den*d)**2
        wnext=[max(1,Q*Q*base**2//(base+int(row@row))**2) for row in rad]
        if wnext==w:
            break
        w=wnext
    return np.asarray((2*numerator+den)//(2*den),dtype=object)


def centroid_limits(vals,order,wl,wh):
    # Linear-fractional extrema on a weight box give upper weight to a
    # prefix of the smallest (largest) entries and lower weight to the rest.
    wl,wh=list(map(int,wl)),list(map(int,wh))
    base=sum(wl)
    nominal=sum(v*w for v,w in zip(vals,wl))
    low=None;high=None
    for seq,mode in ((order,0),(reversed(order),1)):
        dot=nominal;total=base
        if total:
            if mode: high=ceil_div(dot,total)
            else: low=dot//total
        for i in seq:
            extra=wh[i]-wl[i]
            total+=extra;dot+=extra*vals[i]
            if not total:continue
            if mode:
                z=ceil_div(dot,total)
                high=z if high is None else max(high,z)
            else:
                z=dot//total
                low=z if low is None else min(low,z)
    return low,high


class StationaryBox:
    def __init__(self,x,y,d,rounding):
        X=reference_frame(x,y,d)
        Y=np.asarray(y,dtype=object)
        self.x=X
        self.e=X-Y
        self.n=len(X);self.d=d
        # Independent source-coordinate uncertainty in Euclidean ticks;
        # rotating the first structure and rounding the new reference adds one.
        self.ax,self.ay=1+rounding,rounding
        self.values=[[int(v) for v in A[:,k]] for A in (X,self.e) for k in range(3)]
        self.order=[sorted(range(self.n),key=v.__getitem__) for v in self.values]
        self.a,self.b=np.triu_indices(self.n,1)
        dx=X[self.a]-X[self.b];dy=Y[self.a]-Y[self.b]
        self.cross=np.cross(dx,dy)
        self.G=[];self.lower=[];self.errors=[]
        eye=np.eye(3,dtype=object)
        for xij,yij in zip(dx,dy):
            dot=int(xij@yij);xx=int(xij@xij);yy=int(yij@yij)
            mat=2*dot*eye-np.outer(xij,yij)-np.outer(yij,xij)
            self.G.append(mat.flatten())
            self.lower.append(dot-sqrt_up(xx*yy))
            self.errors.append(2*self.ax*sqrt_up(yy)+2*self.ay*sqrt_up(xx)+4*self.ax*self.ay)
        self.G=np.array(self.G,dtype=object)
        self.lower=np.array(self.lower,dtype=object)
        self.errors=np.array(self.errors,dtype=object)

    def contract(self,lo,hi):
        wl=np.asarray(lo,dtype=object)**2;wh=np.asarray(hi,dtype=object)**2
        lows=wl[self.a]*wl[self.b];highs=wh[self.a]*wh[self.b]
        center=(lows@self.G).reshape((3,3))
        shift=int((highs-lows)@self.lower)-4*int(highs@self.errors)
        values,vectors=np.linalg.eigh(np.asarray(center,dtype=float))
        I=np.eye(3,dtype=object)
        step=max(1,int(np.abs(center).max())//10**13)
        lower=int(values[0])-step
        while not pd3(center-lower*I):
            lower-=step;step*=2
        gap=lower+shift
        if gap<=0:
            return False,lo,hi
        left=self.cross*lows[:,None];right=self.cross*highs[:,None]
        low=np.minimum(left,right).sum(axis=0);high=np.maximum(left,right).sum(axis=0)
        ext=np.maximum(np.abs(low),np.abs(high))
        torque=sqrt_up(int(ext@ext))+int(highs@self.errors)
        if torque>=gap:
            return False,lo,hi
        ranges=[centroid_limits(v,ind,wl,wh) for v,ind in zip(self.values,self.order)]
        if any(l is None or h is None for l,h in ranges):
            return False,lo,hi
        xmean=ranges[:3];emean=ranges[3:]
        L=lo.copy();H=hi.copy();d2=self.d*self.d
        for i in range(self.n):
            radsq=low_sq=high_sq=0
            for j in range(3):
                radius=max(abs(int(self.x[i,j])-k) for k in xmean[j])
                radsq+=radius**2
                l=int(self.e[i,j])-emean[j][1]
                h=int(self.e[i,j])-emean[j][0]
                low_sq+=max(0,l,-h)**2
                high_sq+=max(abs(l),abs(h))**2
            radius=sqrt_up(radsq)+2*self.ax
            margin=ceil_div(2*torque*radius,gap)+2*(self.ax+self.ay)
            residual_lo=max(0,isqrt(low_sq)-margin)
            residual_hi=sqrt_up(high_sq)+margin
            L[i]=max(L[i],Q*d2//(d2+residual_hi**2))
            H[i]=min(H[i],ceil_div(Q*d2,d2+residual_lo**2))
        return any(a>b for a,b in zip(L,H)),L,H
