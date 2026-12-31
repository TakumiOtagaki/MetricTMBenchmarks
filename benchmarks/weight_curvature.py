"""Contract source score intervals using a weighted Kabsch objective and its rotation gap."""
import argparse
import csv
import gzip
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_trimmed import positive_definite
from benchmarks.trimmed_whole_audit import compact_sums

Q=16384
EIGEN_SHIFT_DIVISOR=10**13
QUATERNION_SCALE=10**8
DIRECT_THRESHOLD_CHECK=False


def ceil_div(a,b):
    return -(-a//b)


def sqrt_up(a):
    r=isqrt(a)
    return r+(r*r!=a)


def pd3(a):
    a,b,c,d,e,f=(int(a[0,0]),int(a[0,1]),int(a[0,2]),int(a[1,1]),int(a[1,2]),int(a[2,2]))
    return a>0 and a*d>b*b and a*(d*f-e*e)-b*(b*f-c*e)+c*(b*e-c*d)>0


def kernel(stat,weights):
    w=np.array(weights,dtype=object)
    W=sum(weights)
    s=w@stat
    sx,sy=s[:3],s[3:6]
    e=W*s[6]-sx@sx-sy@sy
    h=W*s[7:].reshape((3,3))-np.outer(sx,sy)
    tr=h.trace()
    k=np.zeros((4,4),dtype=object)
    k[0,0]=tr
    k[0,1:]=k[1:,0]=[h[1,2]-h[2,1],h[2,0]-h[0,2],h[0,1]-h[1,0]]
    k[1:,1:]=h+h.T-np.eye(3,dtype=object)*tr
    return W,sx,sy,int(e),k


def upper_eigen(estimate,scale,test):
    step=max(1,int(scale)//EIGEN_SHIFT_DIVISOR)
    h=int(estimate)+step
    while not test(h):
        h+=step
        step*=2
    return h


def eigen_bounds(k):
    kf=np.asarray(k,dtype=float)
    evals,vecs=np.linalg.eigh(kf)
    p=np.rint(vecs[:,-1]*QUATERNION_SCALE).astype(np.int64).astype(object)
    P=int(p@p)
    axis=int(np.argmax(np.abs(p)))
    basis=np.zeros((4,3),dtype=object)
    for j,other in enumerate(i for i in range(4) if i!=axis):
        basis[other,j]=p[axis]
        basis[axis,j]=-p[other]
    gram=basis.T@basis
    block=basis.T@k@basis
    I=np.eye(4,dtype=object)
    scale=max(1,int(np.abs(k).max()))
    upper=upper_eigen(evals[-1],scale,lambda u:positive_definite(u*I-k))
    # The largest Rayleigh value on p^perp is an upper bound for lambda_2.
    upper2=upper_eigen(evals[-2],scale,lambda u:pd3(u*gram-block))
    ray=int(p@k@p)
    gap=ray//P-upper2
    return p,P,ray,upper,gap


def source_radius_box(x,y,stat,d,rounding,lo,hi,weights,denom,hints=None,tau_num=4,tau_den=5):
    # weights represent 5*denom^2 times the chosen nonnegative slope.
    n=len(lo);W=sum(weights)
    if not W:
        return False,lo,hi
    beta=0
    for l,h,w in zip(lo,hi,weights):
        # 5*(Q-l)*(Q-h) when the slope is the exact interval chord.
        if w==5*l*h:
            beta+=5*(denom-l)*(denom-h)
        else:
            if l==0 and w:
                raise ValueError('positive slope with unbounded residual')
            upper=(denom-h)*(5*denom*h-w)//h if h else 5*denom**2
            lower=(denom-l)*(5*denom*l-w)//l if l else 5*denom**2
            beta+=min(upper,lower)
    T=ceil_div(d*d*5*n*denom**2*(tau_den-tau_num),tau_den)-d*d*beta
    if T<0:
        return True,lo,hi
    if rounding:
        T+=3*W+2*sqrt_up(T)*sqrt_up(3*W)
    W,sx,sy,e,k=kernel(stat,weights)
    if DIRECT_THRESHOLD_CHECK and positive_definite((e-W*T)*np.eye(4,dtype=object)-2*k):
        return True,lo,hi
    p,P,ray,lambda_hi,gap=eigen_bounds(k)
    vlow=max(0,(e-2*lambda_hi)//W)
    if T<vlow:
        return True,lo,hi
    if gap<=0:
        return False,lo,hi
    eref=ceil_div(e*P-2*ray,W*P)
    if eref<vlow:
        raise ArithmeticError('inconsistent weighted objective enclosure')
    xi=W*x-sx
    eta=W*y-sy
    pv=p[1:]
    cross=np.cross(np.broadcast_to(pv,xi.shape),xi)
    second=np.cross(np.broadcast_to(pv,xi.shape),cross)
    difference=P*(xi-eta)+2*(p[0]*cross+second)
    rden=W*P
    # Cross-check this explicit rational rotation against the independent
    # quaternion quadratic before using it as a center.
    direct=sum(w*int(row@row) for w,row in zip(weights,difference))
    if direct!=W*P*(e*P-2*ray):
        raise ArithmeticError('reference quaternion convention mismatch')
    L,H=lo.copy(),hi.copy()
    qcenter=[]
    safe_scores=[]
    for i in range(n):
        offset=int(xi[i]@xi[i])
        radius=sqrt_up(ceil_div((T-vlow)*(gap+2*offset),W*gap))
        reference_error=sqrt_up(ceil_div(2*offset*(eref-vlow),W*gap))
        rho2=int(difference[i]@difference[i])
        rlo=isqrt(rho2)//rden
        rhi=ceil_div(sqrt_up(rho2),rden)
        dsq=d*d*rden*rden
        qcenter.append(denom*dsq//(dsq+rho2))
        # A candidate pose on the grid is also a valid pose on the source.
        radius_upper=rhi+2*rounding
        safe_scores.append(10**12*d*d//(d*d+radius_upper*radius_upper) if rounding else
                           10**12*dsq//(dsq+rho2))
        error=radius+reference_error+2*rounding
        lower=max(0,rlo-error)
        upper=rhi+error
        L[i]=max(L[i],denom*d*d//(d*d+upper*upper))
        H[i]=min(H[i],ceil_div(denom*d*d,d*d+lower*lower))
    if hints is not None:
        hints['score']=qcenter
        total=sum(safe_scores)
        if total>hints.get('best_pose',0):
            hints['best_pose']=total
            hints['weights']=weights.copy()
            hints['quaternion']=list(map(int,p))
    return any(a>b for a,b in zip(L,H)),L,H


class DistanceGaps:
    """Integer consequences of |len_X(i,j)-len_Y(i,j)| <= r_i+r_j."""
    def __init__(self,x,y,d,rounding,tau_num=4,tau_den=5):
        self.num,self.den=tau_num,tau_den
        n=len(x)
        self.gap=np.zeros((n,n),np.int64)
        self.far=np.zeros(n,np.int64)
        self.d=int(d)
        for i in range(n):
            for j in range(i+1,n):
                xx=int((x[i]-x[j])@(x[i]-x[j]))
                yy=int((y[i]-y[j])@(y[i]-y[j]))
                delta=max(0,isqrt(xx)-sqrt_up(yy)-4*rounding,
                          isqrt(yy)-sqrt_up(xx)-4*rounding)
                self.gap[i,j]=self.gap[j,i]=delta
                total=sqrt_up(xx)+sqrt_up(yy)+4*rounding
                self.far[i]=max(self.far[i],total)
                self.far[j]=max(self.far[j],total)
        self.far+=sqrt_up(ceil_div(self.d**2*(tau_den-tau_num),tau_num))

    def contract(self,lo,hi):
        n=len(lo);d2=self.d**2
        for _ in range(2):
            total=sum(hi)
            if self.den*total<self.num*n*Q:return True,lo,hi
            lo=[max(l,self.num*n*Q//self.den-total+h) for l,h in zip(lo,hi)]
            if any(l>h for l,h in zip(lo,hi)):return True,lo,hi
            rmax=[min(int(far),sqrt_up(ceil_div(d2*(Q-l),l))) if l else int(far)
                  for l,far in zip(lo,self.far)]
            rmin=np.maximum(0,(self.gap-np.asarray(rmax)[:,None]).max(axis=0))
            hi=[min(h,ceil_div(Q*d2,d2+int(r)**2)) for h,r in zip(hi,rmin)]
            if any(l>h for l,h in zip(lo,hi)):return True,lo,hi
        return False,lo,hi


def solve(x,y,d,rounding,low,high,bins,nodecap=2000,iterations=3,adaptive=False,summary=None,stationary=None,geometry=False,tau_num=4,tau_den=5):
    if not 0<tau_num<=tau_den:raise ValueError("invalid cutoff")
    x=np.asarray(x,dtype=object)
    y=np.asarray(y,dtype=object)
    stat=compact_sums(x,y).astype(object)
    n=len(x)
    low=[int(v)*Q//bins for v in low]
    high=[ceil_div(int(v)*Q,bins) for v in high]
    hints={}
    geometric=DistanceGaps(x,y,d,rounding,tau_num,tau_den) if geometry else None
    if geometric is not None:
        low=[max(l,Q*d*d//(d*d+int(r)**2)) for l,r in zip(low,geometric.far)]
    stack=[(low,high)]
    visited=0
    leaves=0
    first_width=None
    while stack and visited<nodecap:
        lo,hi=stack.pop()
        visited+=1
        reject=False
        for it in range(iterations):
            total=sum(hi)
            if tau_den*total<tau_num*n*Q:
                reject=True;break
            lo=[max(l,tau_num*n*Q//tau_den-total+h) for l,h in zip(lo,hi)]
            if any(l>h for l,h in zip(lo,hi)):
                reject=True;break
            if geometric is not None:
                reject,lo,hi=geometric.contract(lo,hi)
                if reject:break
            if stationary is not None:
                reject,lo,hi=stationary.contract(lo,hi)
                if reject:
                    break
            weights=[5*l*h for l,h in zip(lo,hi)]
            reject,L,H=source_radius_box(x,y,stat,d,rounding,lo,hi,weights,Q,hints,tau_num,tau_den)
            if adaptive and not reject and 'score' in hints:
                trial=[]
                for l,h,q in zip(L,H,hints['score']):
                    v=5*l*h
                    if q>h:
                        v=0
                    elif q<l and q>0:
                        v=min(20*Q*Q,max(v+1,v*l*l//(q*q)))
                    trial.append(v)
                if trial!=[5*l*h for l,h in zip(L,H)]:
                    reject,L,H=source_radius_box(x,y,stat,d,rounding,L,H,trial,Q,hints,tau_num,tau_den)
            if reject:
                break
            if L==lo and H==hi:
                break
            lo,hi=L,H
        if reject:
            continue
        if first_width is None:
            first_width=sum(h-l for l,h in zip(lo,hi))/(n*Q)
        j=max(range(n),key=lambda i:(np.sqrt(hi[i])-np.sqrt(lo[i])) if hi[i]-lo[i]>1 else -1)
        predicted=None
        if adaptive and 'score' in hints:
            gaps=[(q-l)*(h-q)/max(q,1) if l<q<h and h-l>1 else 0
                  for l,h,q in zip(lo,hi,hints['score'])]
            if max(gaps)>0:
                j=int(np.argmax(gaps))
                quarter=(hi[j]-lo[j])//5
                predicted=max(lo[j]+quarter,min(hi[j]-quarter,hints['score'][j]))
        if hi[j]-lo[j]<2:
            leaves+=1
            continue
        mid=min(hi[j]-1,max(lo[j]+1,int((np.sqrt(lo[j])+np.sqrt(hi[j]))**2/4+.5)))
        if predicted is not None:
            mid=max(lo[j]+1,min(hi[j]-1,predicted))
        right=lo.copy();right[j]=mid
        left=hi.copy();left[j]=mid
        stack.extend(((right,hi),(lo,left)))
    if summary is not None:
        summary.update(hints)
    return not stack and leaves==0,visited,leaves,len(stack),first_width


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/R2454_300k.npz'))
    p.add_argument('--cap',type=int,default=300)
    p.add_argument('--iterations',type=int,default=3)
    p.add_argument('--all',action='store_true')
    p.add_argument('--adaptive',action='store_true')
    args=p.parse_args()
    with np.load(args.grid) as arc:
        x=arc['grid'];names=arc['model_id'];d=3*int(arc['units'])//5
        if str(arc['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('R2454 source digest mismatch')
    with gzip.open(args.input,'rt') as src,args.out.open('x',newline='') as out:
        wr=csv.writer(out,lineterminator='\n')
        wr.writerow(['i','j','archive_i','archive_j','cap','rejected','visited','grid_leaves','pending','mean_root_width','seconds'])
        for row in csv.DictReader(src):
            if int(row['anchor_pruned']) or (not args.all and int(row['cover_pruned'])):
                continue
            i,j=int(row['i']),int(row['j'])
            if names[i]!=int(row['archive_i']) or names[j]!=int(row['archive_j']):
                raise ValueError('source model mismatch')
            tick=perf_counter()
            neg,nodes,leaves,pending,width=solve(x[i],x[j],d,1,row['lo'].split(),row['hi'].split(),
                                                int(row['bins']),args.cap,args.iterations,args.adaptive)
            wr.writerow([i,j,names[i],names[j],args.cap,int(neg),nodes,leaves,pending,width,perf_counter()-tick])
            out.flush()


if __name__=='__main__':
    main()
