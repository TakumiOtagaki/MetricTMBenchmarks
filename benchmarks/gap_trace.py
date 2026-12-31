"""Anytime score intervals on fixed-correspondence RNA3D-Decoy pairs."""
import argparse
import csv
import io
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.fractional_quantized import scale_upper
from benchmarks.test_split import rna_scale

GRID = 10**5
PREC = 10**12
SEED = 20261223


def rotation(p):
    a,b,c,d = [int(v) for v in p]
    return np.array([[a*a+b*b-c*c-d*d,2*(b*c-a*d),2*(b*d+a*c)],
                     [2*(b*c+a*d),a*a+c*c-b*b-d*d,2*(c*d-a*b)],
                     [2*(b*d-a*c),2*(c*d+a*b),a*a+d*d-b*b-c*c]],dtype=object)


def pose_score(source,p,t,den,dlo):
    """R=M/(p.p), t=t_num/den in Angstrom. Round scores down independently."""
    x,y=source
    P=sum(int(i)**2 for i in p)
    assert den>0 and P>0
    diff=(x@rotation(p).T-P*y)*den+P*t*PREC
    numerator=(P*den*dlo)**2
    total=sum(PREC*numerator//(numerator+int(s)) for s in (diff*diff).sum(1))
    return total//len(x)


def edge_cost(x,y,i,j,d):
    def length(z):
        v=z[i]-z[j]
        return isqrt(int(v@v))
    g=max(0,abs(length(x)-length(y))-1)
    if 3*g*g<=4*d*d:
        return PREC*2*g*g//(4*d*d+g*g)
    # w(s)=(3-sqrt(1+4/s^2))/2 on the second branch.
    h=g*g+4*d*d
    return PREC*(3*g-isqrt(h-1)-1)//(2*g)


def run_pair(fn,source,grid,target,i,j,sets,writer,observe=None):
    n=len(source[0])
    x,y=source.astype(float)/PREC
    d=rna_scale(n)
    dhi=scale_upper(n,False,GRID)
    fine=scale_upper(n,False,PREC)
    dlo=fine-1
    b,u=0,PREC
    def rk(q,steps):
        for _ in range(steps):
            w=q*q
            w/=w.sum()
            cx,cy=w@x,w@y
            U,_,V=np.linalg.svd(((x-cx)*w[:,None]).T@(y-cy))
            U[:,-1]*=np.sign(np.linalg.det(U@V))
            R=(U@V).T
            t=cy-R@cx
            q=1/(1+np.sum((x@R.T+t-y)**2,axis=1)/d**2)
        p=np.rint(np.roll(Rotation.from_matrix(R).as_quat(),1)*10**10).astype(np.int64)
        nt=np.rint(t*PREC).astype(np.int64).astype(object)
        lower=pose_score(source,p,nt,PREC,dlo)
        assert abs(lower/PREC-q.mean())<1e-6
        if observe is not None:
            observe(lower,x@R.T+t)
        return lower,q
    def record(stage,tau='',nodes=0,answer='',raw=0,polished=0):
        assert 0<=b<=u<=PREC
        logs.append([stage,perf_counter()-start,b,u,tau,nodes,answer,raw,polished])
    logs=[]
    start=perf_counter()
    b,q=rk(np.ones(n),1)
    record('Kabsch')
    costs={}
    def cost(a,c):
        key=(min(a,c),max(a,c))
        if key not in costs:
            costs[key]=edge_cost(*source,*key,fine)
        return costs[key]
    u=PREC-max(sum(cost(a,c) for a,c in zip(m[::2],m[1::2])) for m in sets)//n
    record('8 matchings')
    initial,q10=rk(q,10)
    b=max(b,initial)
    record('RK10')
    D=np.zeros((n,n),dtype=np.int64)
    for a in range(n):
        for c in range(a):
            D[a,c]=D[c,a]=cost(a,c)
    row,col=linear_sum_assignment(D,maximize=True)
    u=min(u,PREC-int(D[row,col].sum())//(2*n))
    record('assignment')
    # Each probe restarts a score-box tree. A budget limit never changes U.
    lo,hi=np.zeros(n,np.int64),np.ones(n,np.int64)
    for k,cap in enumerate([32,64,128,256,512,512],1):
        if u-b<PREC//10000:
            record(f'cycle{k}',answer='skip')
            continue
        if k in (1,4):
            floor=b
        floor=max(floor,b)
        num=min(999999,max(1,(floor+u)*500000//PREC))
        counts=np.zeros(8,np.int64)
        w,p=np.zeros(n,np.int64),np.zeros(4,np.int64)
        state=fn(*grid,n,dhi,1,cap,lo,hi,1,1,1,counts,w,p,num,1000000)
        assert state in (0,1,2)
        if state==1:
            u=min(u,num*(PREC//1000000))
        else:
            floor=num*(PREC//1000000)
        raw=polished=0
        if w.any() and p.any():
            # Use precisely the grid-centred translation with the original coordinates.
            W=sum(map(int,w))
            P=sum(int(h)**2 for h in p)
            gx,gy=grid.astype(object)
            t=P*(w@gy)-rotation(p)@(w@gx)
            den=GRID*W*P
            raw=pose_score(source,p,t,den,dlo)
            z=x@(rotation(p).astype(float)/P).T+np.asarray(t/den,float)
            q0=1/(1+np.sum((z-y)**2,axis=1)/d**2)
            assert abs(raw/PREC-q0.mean())<1e-7
            if observe is not None:
                observe(raw,z)
            polished,_=rk(q0,10)
            b=max(b,raw,polished)
        record(f'cycle{k}',num,int(counts[0]),'reject' if state==1 else 'open',raw,polished)
    # Controls are timed separately, never fed back into the trace.
    check=perf_counter()
    extended,_=rk(q10,90)
    t100=perf_counter()-check
    check=perf_counter()
    half=n//2
    five=initial
    for left in np.linspace(0,n-half,4).astype(int):
        mask=np.zeros(n)
        mask[left:left+half]=1
        _,q0=rk(mask,1)
        five=max(five,rk(q0,10)[0])
    t5=perf_counter()-check
    assert max(five,extended)<=u
    for log in logs:
        writer.writerow([target,n,i,j,*log,extended,t100,five,t5])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pairs',type=int,default=10)
    args=parser.parse_args()
    fn=load_kernel(args.work/'kernel.so',True)
    warm=True
    with args.output.open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('target,L,i,j,stage,seconds,B,U,tau_millionths,nodes,test,raw,polished,RK100,extra90_s,five,extra4_s'.split(','))
        for path in sorted((args.work/'cache').glob('*.npz')):
            target=path.stem
            dec=np.load(path)['decimal']
            n=dec.shape[1]
            sets=[np.random.default_rng(k+int(target,36)).permutation(n) for k in range(8)]
            rng=np.random.default_rng(SEED+int(target,36))
            assert len(dec)==152
            subset=rng.permutation(len(dec))[:2*args.pairs].reshape(-1,2)
            for a,c in subset:
                i,j=sorted((a,c))
                z=dec[[i,j]]
                coords=[Fraction(str(v))*PREC for v in z.flat]
                assert all(v.denominator==1 for v in coords)
                source=np.array([int(v) for v in coords],object).reshape(z.shape)
                grid=np.array([round(v*GRID/PREC) for v in coords],np.int64).reshape(z.shape)
                if warm:
                    run_pair(fn,source,grid,target,i,j,sets,csv.writer(io.StringIO()))
                    warm=False
                run_pair(fn,source,grid,target,i,j,sets,writer)
            f.flush()
            print(target,flush=True)


if __name__=='__main__':
    main()
