"""Find and certify one pose per model for an entire threshold clique."""
import argparse
import csv
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_pilot import groups
from benchmarks.remaining_poses import poses
from benchmarks.test_split import rna_scale


def left_jacobians(vectors):
    """Differential of SO(3) exponential, in the frame of the rotated points."""
    n=len(vectors)
    cross=np.zeros((n,3,3))
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        cross[:,i,j]=-vectors[:,k]
        cross[:,j,i]=vectors[:,k]
    theta=np.linalg.norm(vectors,axis=1)
    a=np.full(n,.5);b=np.full(n,1/6)
    use=theta>1e-4
    a[use]=(1-np.cos(theta[use]))/theta[use]**2
    b[use]=(theta[use]-np.sin(theta[use]))/theta[use]**3
    return np.eye(3)[None,:,:]+a[:,None,None]*cross+b[:,None,None]*(cross@cross)


class JointScores:
    def __init__(self,centered,d):
        self.coords=centered
        self.d2=d*d
        self.n,self.L=centered.shape[:2]
        self.i,self.j=np.triu_indices(self.n,1)
        self.cached=None

    def decode(self,param):
        v=np.vstack((np.zeros(6),np.asarray(param).reshape(-1,6)))
        rot=Rotation.from_rotvec(v[:,:3]).as_matrix()
        return rot,v[:,3:],v[:,:3]

    def evaluate(self,param):
        if self.cached is not None and np.array_equal(param,self.cached):
            return self.scores,self.jac
        rot,tr,vec=self.decode(param)
        p=self.coords@rot.transpose(0,2,1)
        z=p+tr[:,None,:]
        delta=z[self.i]-z[self.j]
        v=1/(1+np.einsum('pli,pli->pl',delta,delta)/self.d2)
        grad=(-2/(self.L*self.d2))*(v*v)[:,:,None]*delta
        self.scores=v.mean(axis=1)
        jr=left_jacobians(vec)
        g=np.zeros((len(self.i),self.n,6))
        edges=np.arange(len(self.i))
        for idx,sign in ((self.i,1),(self.j,-1)):
            torque=np.cross(p[idx],grad).sum(axis=1)
            g[edges,idx,:3]=sign*np.einsum('pi,pij->pj',torque,jr[idx])
            g[edges,idx,3:]=sign*grad.sum(axis=1)
        self.jac=g[:,1:,:].reshape(len(edges),-1)
        self.cached=np.array(param,copy=True)
        return self.scores,self.jac


def fit_group(coords,d):
    centered=coords-coords.mean(axis=1,keepdims=True)
    state=JointScores(centered,d)
    best=-1.;initial=None
    for anchor in range(len(coords)):
        row_rots=[]
        for x in centered:
            r,_=poses(x,centered[anchor],np.ones((1,len(x))))
            row_rots.append(r[0])
        # Gauge-fix model zero before evaluating or optimizing.
        rots=(np.stack(row_rots)@row_rots[0].T).transpose(0,2,1)
        v=Rotation.from_matrix(rots[1:]).as_rotvec()
        trial=np.hstack((v,np.zeros_like(v))).ravel()
        value=state.evaluate(trial)[0].min()
        if value>best:
            best=value;initial=trial
    param=initial
    if best<.805:
        def constraints(a): return state.evaluate(a[:-1])[0]-a[-1]
        def jac(a):
            J=state.evaluate(a[:-1])[1]
            return np.column_stack((J,-np.ones(len(J))))
        grad=np.r_[np.zeros(len(initial)),-1.]
        # Stop once a feasible placement clears the cutoff with rounding margin.
        # A threshold test need not find the maximum achievable common-frame score.
        cons={'type':'ineq','fun':constraints,'jac':jac}
        result=minimize(lambda a:-a[-1],np.r_[initial,best],jac=lambda a:grad,
                        constraints=[cons],bounds=[(None,None)]*len(initial)+[(0,.805)],
                        method='SLSQP',options={'ftol':1e-11,'maxiter':120})
        if state.evaluate(result.x[:-1])[0].min()>best:param=result.x[:-1]
    r,t,_=state.decode(param)
    row=r.transpose(0,2,1)
    t=t-np.einsum('ni,nij->nj',coords.mean(axis=1),row)
    return best,row,t


def integer_matrix(q):
    x,y,z,w=map(int,q)
    n=x*x+y*y+z*z+w*w
    return n,np.array([[n-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),n-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),n-2*(x*x+y*y)]],dtype=object)


def verify_group(grid,r,t,dlo):
    quaternion=np.rint(Rotation.from_matrix(r).as_quat()*1e8).astype(np.int64)
    translation=np.rint(t*10000).astype(np.int64)
    placed=[]
    for k,q in enumerate(quaternion):
        den,mat=integer_matrix(q)
        placed.append((grid[k].astype(object)@mat+translation[k].astype(object)*den,den))
    unit=10**8
    proof=[]
    for i,j in combinations(range(len(grid)),2):
        x,n=placed[i];y,m=placed[j]
        diff=x*m-y*n;total=0
        for site in diff:
            radius=isqrt(sum(int(v)**2 for v in site))//(n*m)+3
            total+=unit*dlo*dlo//(dlo*dlo+radius*radius)
        proof.append((i,j,total,len(grid[i])*unit))
    return proof,quaternion,translation


def run(a):
    manifest=groups()
    with a.groups.open() as f: rows=[r for r in csv.DictReader(f) if r['stage']==a.stage and r['distinct_methods']=='0']
    if len(rows)!=42 or len({r['target'] for r in rows})!=42:raise ValueError('incomplete clique roster')
    with a.output.open('x') as out,a.output.with_suffix('.poses.csv').open('x') as pos,a.output.with_suffix('.scores.csv').open('x') as edges:
        w=csv.writer(out,lineterminator='\n');pw=csv.writer(pos,lineterminator='\n');ew=csv.writer(edges,lineterminator='\n')
        w.writerow('target n best_anchor_float weakest_num weakest_den verified_group'.split())
        pw.writerow('target model sha256 qx qy qz qw tx ty tz'.split());ew.writerow('target i j num den'.split())
        for row in rows:
            target=row['target'];idx=list(map(int,row['members'].split()))
            if len(idx)!=int(row['clique_size']) or len(idx)!=int(row['possible_size']):raise ValueError('not a maximum clique')
            if len(idx)==1:
                w.writerow([target,1,'','','',1]);continue
            shas=[manifest[target][i]['sha256'] for i in idx]
            coords=np.stack([np.load(a.cache/(sha+'.npy')) for sha in shas])
            grid=np.stack([np.load(a.cache/(sha+'.grid.npy')) for sha in shas])
            L=coords.shape[1]
            baseline,r,t=fit_group(coords,rna_scale(L));proof,q,tr=verify_group(grid,r,t,scale_interval(L)[0])
            for model,sha,quat,shift in zip(idx,shas,q,tr):pw.writerow([target,model,sha,*quat,*shift])
            for i,j,num,den in proof:ew.writerow([target,idx[i],idx[j],num,den])
            _,_,num,den=min(proof,key=lambda e:e[2])
            w.writerow([target,len(idx),baseline,num,den,int(5*num>=4*den)]);out.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','groups','output'):p.add_argument(key,type=Path)
    p.add_argument('--stage',default='rigid_final')
    run(p.parse_args())
