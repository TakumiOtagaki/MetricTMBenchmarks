"""Check simultaneous poses for maximum cliques of the four deposited protein ensembles."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from benchmarks.fractional_positive_audit import fit_rt,d_lower,GRID
from benchmarks.joint_consensus import JointScores,verify_group


def place(models,d,cutoff):
    center=models.mean(axis=1,keepdims=True);x=models-center
    n,L=x.shape[:2];state=JointScores(x,d);best=-1.;chosen=None
    for anchor in range(n):
        w=np.ones((1,L,1))
        for _ in range(10):
            r,t,z=fit_rt(x,x[anchor:anchor+1],w)
            residual=z-x[anchor:anchor+1]
            w=(1+np.sum(residual**2,axis=-1)/d**2)[:,:,None]**-2
        # Fix the first model's centered pose to identity for the optimizer.
        row=r@r[0].T
        t=(t-t[0])@r[0].T
        trial=np.column_stack((Rotation.from_matrix(row[1:].transpose(0,2,1)).as_rotvec(),t[1:])).ravel()
        scores,_=state.evaluate(trial)
        if scores.min()>best:best=scores.min();chosen=trial
        if best>cutoff+.0002:break
    if best<cutoff+.0002:
        goal=min(.99999,cutoff+.0002)
        grad=np.r_[np.zeros_like(chosen),-1.]
        def cons(v):return state.evaluate(v[:-1])[0]-v[-1]
        def jac(v):
            J=state.evaluate(v[:-1])[1]
            return np.column_stack((J,-np.ones(len(J))))
        sol=minimize(lambda a:-a[-1],np.r_[chosen,best],jac=lambda a:grad,
                     method='SLSQP',constraints=[{'type':'ineq','fun':cons,'jac':jac}],
                     bounds=[(None,None)]*len(chosen)+[(0,goal)],options={'maxiter':120,'ftol':2e-11})
        if state.evaluate(sol.x[:-1])[0].min()>best:chosen=sol.x[:-1]
    r,t,_=state.decode(chosen);row=r.transpose(0,2,1)
    return row,t-np.einsum('ni,nij->nj',center[:,0],row)


def run(src,dest):
    with (dest/'nmr_cliques.csv').open() as f:rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in rows:
        assert r['lower_size']==r['upper_size']
        g=tuple(int(v) for v in r['deposited_witness_models'].split())
        groups[r['pdb'],g].append(int(r['cutoff']))
    with (dest/'nmr_common.csv').open('w') as f,(dest/'nmr_common_poses.csv').open('w') as p:
        w=csv.writer(f,lineterminator='\n');poses=csv.writer(p,lineterminator='\n')
        w.writerow('pdb cutoff models pairwise_max_size common_frame_achieves_size weakest_lower_num weakest_lower_den seconds_for_distinct_group'.split())
        poses.writerow('pdb strongest_cutoff member qx qy qz qw tx_1e4 ty_1e4 tz_1e4'.split())
        for (tag,g),cuts in groups.items():
            t0=perf_counter()
            if len(g)==1:
                for t in cuts:w.writerow([tag,t,g[0],1,1,'','',''])
                continue
            z=np.load(src/(tag+'_nmr.npz'));idx=np.array(g)-1;models=z['coords'][idx];L=models.shape[1]
            d=1.24*np.cbrt(L-15)-1.8;r,tr=place(models,d,max(cuts)/100)
            edges,q,shifts=verify_group(z['coarse'][idx],r,tr,d_lower(L,True,GRID))
            lo=min(Fraction(a,b) for _,_,a,b in edges);elapsed=perf_counter()-t0
            for t in cuts:
                w.writerow([tag,t,' '.join(map(str,g)),len(g),int(lo>=Fraction(t,100)),lo.numerator,lo.denominator,elapsed if t==max(cuts) else ''])
            poses.writerows([tag,max(cuts),m,*v,*shift] for m,v,shift in zip(g,q,shifts));f.flush();p.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();run(a.source,a.dest)
