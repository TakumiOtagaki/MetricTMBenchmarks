"""Verify one common placement for a large mutually qualifying protein prediction set."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from benchmarks.closest_pool import common_scores
from benchmarks.fractional_positive_audit import GRID,QUAT,d_lower,fit_rt,lower_num,placed,quantize
from benchmarks.fractional_quantized import UNIT
from benchmarks.joint_consensus import left_jacobians

def fit(models,d,threshold):
    center=models.mean(axis=1);x=models-center[:,None]
    n,L=x.shape[:2];ii,jj=np.triu_indices(n,1);best=-1.
    for anchor in np.unique(np.linspace(0,n-1,min(9,n),dtype=int)):
        w=np.ones((1,L,1))
        for _ in range(12):
            r,t,z=fit_rt(x,x[anchor:anchor+1],w)
            w=(1+np.sum((z-x[anchor:anchor+1])**2,axis=-1)/d**2)[:,:,None]**-2
        r=r@r[0].T
        # The original fitted translations must be rotated by the same gauge.
        # Refit without gauge loss by using the already placed point arrays.
        trial_z=z-z[0].mean(axis=0)
        score=common_scores(trial_z,ii,jj,d).min()
        if score>best:
            best=score
            # Map the obtained arrangement to the unrotated first centered model.
            u,_tr,_=fit_rt(trial_z[:1],x[:1],np.ones((1,L,1)))
            gauge=u[0];mapped=trial_z@gauge;tr=mapped.mean(axis=1)
            rot=Rotation.from_matrix(r.transpose(0,2,1)).as_rotvec()
            chosen=np.column_stack((rot[1:],tr[1:]-tr[0])).ravel()
        if best>threshold+.0003:break
    def frame(v):
        p=np.vstack((np.zeros(6),v.reshape(-1,6)))
        r=Rotation.from_rotvec(p[:,:3]).as_matrix().transpose(0,2,1)
        rotated=x@r
        return rotated+p[:,None,3:],rotated,p,r
    def penalty(v):
        z,rotated,p,r=frame(v);s=common_scores(z,ii,jj,d);deficit=np.maximum(0.,threshold+.0003-s)
        loss=np.dot(deficit,deficit)
        ids=np.flatnonzero(deficit);grad=np.zeros_like(p)
        rot_deriv=left_jacobians(p[:,:3])
        for off in range(0,len(ids),64):
            ix=ids[off:off+64];a,b=ii[ix],jj[ix]
            delta=z[a]-z[b];site=1/(1+np.sum(delta*delta,axis=-1)/d**2)
            # d(loss)/d(coordinate A) = -2 deficit * d(score)/d(coordinate A).
            u=4*deficit[ix,None,None]*site[:,:,None]**2*delta/(L*d*d)
            for ind,sign in [(a,1),(b,-1)]:
                torque=np.cross(rotated[ind],u).sum(axis=1)
                orient=np.einsum('ki,kij->kj',torque,rot_deriv[ind])
                np.add.at(grad[:,:3],ind,sign*orient);np.add.at(grad[:,3:],ind,sign*u.sum(axis=1))
        return loss,grad[1:].ravel()
    z,_,_,_=frame(chosen)
    base=common_scores(z,ii,jj,d).min()
    if abs(base-best)>1e-8:raise ArithmeticError('common-frame gauge changed pair scores')
    if base<threshold+.0002:
        result=minimize(penalty,chosen,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-17,'gtol':3e-10,'maxls':25})
        v=result.x
        z,_,_,_=frame(v)
        if common_scores(z,ii,jj,d).min()>base:chosen=v
    z,_,p,r=frame(chosen)
    return r,p[:,3:]-np.einsum('ni,nij->nj',center,r),base,common_scores(z,ii,jj,d).min()

def run(src,dest,cut):
    with (dest/'prediction_cliques.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['roster']=='all_files' and int(r['cutoff'])==cut]
    if len(rows)!=4:raise ValueError('missing predictor clique rows')
    with (dest/f'predicted_common{cut}.csv').open('w') as f,(dest/f'predicted_common{cut}_poses.csv').open('w') as fp:
        w=csv.writer(f,lineterminator='\n');wp=csv.writer(fp,lineterminator='\n')
        w.writerow('target cutoff files pairwise_possible common_verified weakest_numerator denominator anchor_score final_pose_score seconds'.split())
        wp.writerow('target local_index qx qy qz qw tx_1e4 ty_1e4 tz_1e4'.split())
        for row in rows:
            tic=perf_counter();tag=row['target'];z=np.load(src/(tag+'_predictions.npz'));idx=list(map(int,row['representative_local_models'].split()))
            x=z['coords'][idx];L=x.shape[1];d=1.24*np.cbrt(L-15)-1.8
            r,t,start,end=fit(x,d,cut/100);q,tr=quantize(r,t,GRID,QUAT)
            clouds=np.stack([placed(a,b,c) for a,b,c in zip(z['coarse'][idx],q,tr)])
            den=UNIT*L;dlo=d_lower(L,True,GRID)
            lo=min(int(lower_num(a,b,dlo)) for k,a in enumerate(clouds) for b in clouds[:k])
            w.writerow([tag,cut,len(idx),row['possible_size'],int(lo*100>=den*cut),lo,den,start,end,perf_counter()-tic])
            wp.writerows([tag,k,*a,*b] for k,a,b in zip(idx,q,tr));f.flush();fp.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('--cutoff',type=int,default=80)
    a=p.parse_args();run(a.source,a.dest,a.cutoff)
