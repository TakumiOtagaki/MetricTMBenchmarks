"""Construct one common placement for the largest certified R2454 clique."""
import argparse
import csv
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from benchmarks.md_r2454_cover import MANIFEST
from benchmarks.md_r2454_results import maximal_cliques
from benchmarks.remaining_poses import poses


def placement(coords):
    """Keep the first centered model fixed, optimize the worst of six scores."""
    n,length,_ = coords.shape
    centered=coords-coords.mean(axis=1,keepdims=True)
    pairs=np.array(list(combinations(range(n),2)))
    initial=[]
    for model in centered[1:]:
        r,t=poses(model,centered[0],np.ones((1,length)))
        initial.extend([*Rotation.from_matrix(r[0]).as_rotvec(),*t[0]])
    def decode(param):
        v=np.asarray(param).reshape(n-1,6)
        r=np.concatenate((np.eye(3)[None],Rotation.from_rotvec(v[:,:3]).as_matrix()))
        t=np.vstack((np.zeros(3),v[:,3:]))
        return r,t
    def score(param):
        r,t=decode(param)
        xyz=centered @ r+t[:,None,:]
        loss=((xyz[pairs[:,0]]-xyz[pairs[:,1]])/.6)**2
        return (1/(1+loss.sum(axis=-1))).mean(axis=1)
    baseline=score(initial)
    objective=lambda v:-v[-1]
    cons={'type':'ineq','fun':lambda v:score(v[:-1])-v[-1]}
    start=np.r_[initial,baseline.min()]
    result=minimize(objective,start,constraints=[cons],method='SLSQP',
                    options={'ftol':1e-12,'maxiter':300})
    # A feasible placement is verified separately, regardless of the solver's status.
    params=result.x[:-1] if score(result.x[:-1]).min()>=baseline.min() else initial
    r,t=decode(params)
    t-=np.einsum('ki,kij->kj',coords.mean(axis=1),r)
    return pairs,r,t,baseline,score(params)


def matrix(q):
    a,b,c,w=map(int,q)
    n=a*a+b*b+c*c+w*w
    return n,np.array([[n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                       [2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)],
                       [2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)]],dtype=object)


def verify(fine,quats,trans,i,j):
    ni,ai=matrix(quats[i]); nj,aj=matrix(quats[j])
    den=ni*nj
    diff=(fine[i].astype(object)@ai)*nj-(fine[j].astype(object)@aj)*ni
    diff+=(trans[i].astype(object)-trans[j].astype(object))*den
    score=0
    for row in diff:
        # Two source coordinates are each rounded independently to 1e-6 Å;
        # the sum of their Euclidean errors is <= sqrt(3) input units.
        radius=isqrt(sum(int(k)**2 for k in row))//den+3
        score+=10**15*600000**2//(600000**2+radius*radius)
    return score,len(fine[i])*10**15


def run(cache,grid,labels,folder):
    with MANIFEST.open() as f:
        roster=list(csv.DictReader(f))
    with np.load(labels) as z:
        states=z['R2454']
    x,y=np.triu_indices(len(roster),1)
    cliques=maximal_cliques(x,y,states==1)
    group=np.array(cliques[0])
    if len(group)!=4 or len(cliques[1])>=4:
        raise ValueError('Expected exactly one certified four-model clique')
    ids=np.array([int(roster[k]['archive_identifier']) for k in group])
    index=np.array([int(roster[k]['cache_index']) for k in group])
    with np.load(cache) as z:
        np.testing.assert_array_equal(z['model_id'][index],ids)
        coords=z['coords'][index].astype(float)
    with np.load(grid) as z:
        fine=z['fine'][group]
    pairs,rot,shift,initial,scores=placement(coords)
    quat=np.rint(Rotation.from_matrix(rot).as_quat()*10**12).astype(np.int64)
    trans=np.rint(shift*10**6).astype(np.int64)
    with (folder/'quartet_poses.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('i','archive_id','qx','qy','qz','qw','tx','ty','tz','translation_den'))
        for k in range(len(group)):
            writer.writerow((group[k],ids[k],*quat[k],*trans[k],10**6))
    with (folder/'quartet_scores.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('i','j','archive_i','archive_j','initial_float','joint_float',
                         'lower_num','lower_den'))
        for k,(i,j) in enumerate(pairs):
            num,den=verify(fine,quat,trans,i,j)
            if num/den>scores[k]+1e-12:
                raise ArithmeticError('Source lower score exceeds the proposed score')
            writer.writerow((group[i],group[j],ids[i],ids[j],initial[k],scores[k],num,den))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['cache','grid','labels','folder']:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.cache,args.grid,args.labels,args.folder)
