"""All triangle Kabsch envelopes from labeled side lengths, with LP cut generation."""
import argparse
import csv
import gzip
import warnings
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment,linprog,OptimizeWarning
from scipy.spatial.distance import pdist,squareform

from benchmarks.residual_layers import load_decoys
from benchmarks.trimmed_envelope import incidence
from metrictm import two_point_penalty


@lru_cache(maxsize=None)
def triangles(n):
    return np.array(list(combinations(range(n),3)),dtype=np.int32)


def group_values(x,y,trips):
    """Normalized input distance matrices already include the common d."""
    gain=np.empty(len(trips))
    for a in range(0,len(trips),8192):
        ix=trips[a:a+8192]
        i,j,k=ix.T
        dx=np.array([x[i,j],x[i,k],x[j,k]])
        dy=np.array([y[i,j],y[i,k],y[j,k]])
        e2=((dx-dy)**2).min(axis=0)/2
        def gram(d):
            aa,ab,bc=d*d
            return aa/2,(2*ab+2*bc-aa)/6,(ab-bc)/np.sqrt(12)
        xx,yy,xy=gram(dx)
        aa,bb,ab=gram(dy)
        det_x=np.maximum(0.,xx*yy-xy*xy)
        det_y=np.maximum(0.,aa*bb-ab*ab)
        nt=xx*aa+yy*bb+2*xy*ab+2*np.sqrt(det_x*det_y)
        e3=np.maximum(0.,xx+yy+aa+bb-2*np.sqrt(np.maximum(nt,0.))-1e-10*(1+xx+yy+aa+bb))
        # The two nonzero slopes either meet at k=2 or pool across k=2.
        left=np.minimum(e2,e3/2)
        right=e3-left
        envelope=left/(1+left)+right/(1+right)
        trim=np.maximum(e3/(1+e3),np.minimum(2*e2/(1+e2),3*e2/(2+e2)))
        gain[a:a+len(ix)]=np.maximum(trim,envelope)
    return gain


def assignment_prices(w):
    """A symmetric optimal vertex-price vector for complete two-site packing."""
    rows,p=linear_sum_assignment(w,maximize=True)
    selected=w[rows,p]
    diff=w-selected[:,None]
    v=np.zeros(len(w))
    for _ in range(len(w)):
        new=np.maximum(v,np.max(diff+v[p,None],axis=0))
        if np.max(new-v)<1e-13:
            break
        v=new
    u=selected-v[p]
    prices=.5*(u+v)
    if (prices[:,None]+prices-w).min()<-1e-10:
        raise ArithmeticError('assignment dual edge deficit')
    return selected.sum()/2,prices


def packed(x,y,rounds=6):
    n=len(x)
    tri=triangles(n)
    tick=perf_counter()
    edge=two_point_penalty(abs(x-y))
    base,prices=assignment_prices(edge)
    geom_start=perf_counter()
    gain=group_values(x,y,tri)
    geom_end=perf_counter()
    edge_ids=np.column_stack(np.triu_indices(n,1))
    edge_gain=edge[edge_ids[:,0],edge_ids[:,1]]
    have=np.zeros(len(tri),dtype=bool)
    best=base
    exact=False
    it=0
    for it in range(rounds+1):
        violation=gain-prices[tri[:,0]]-prices[tri[:,1]]-prices[tri[:,2]]
        violation[have]=-np.inf
        candidates=np.flatnonzero(violation>1e-8)
        if len(candidates)==0:
            exact=True
            break
        if it==rounds:
            break
        budget=2*n
        if len(candidates)>budget:
            ix=np.argpartition(violation[candidates],-budget)[-budget:]
            candidates=candidates[ix]
        have[candidates]=True
        inc=incidence(n,list(edge_ids)+list(tri[have]))
        coeff=np.r_[edge_gain,gain[have]]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            res=linprog(-coeff,A_ub=inc,b_ub=np.ones(n),bounds=(0,None),method='highs',
                        options={'threads':1})
        if not res.success:
            raise ArithmeticError(res.message)
        prices=-res.ineqlin.marginals
        weights=np.maximum(res.x,0.)
        weights/=max(1.,np.max(inc@weights))*(1+2e-12)
        best=max(best,coeff@weights)
    return 1-base/n,1-best/n,it,have.sum(),exact,geom_start-tick,geom_end-geom_start,perf_counter()-geom_end


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--prior',type=Path,default=Path('results/extended_study/conditioned8.csv.gz'))
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--controls',action='store_true')
    args=p.parse_args()
    groups={}
    with gzip.open(args.prior,'rt') as f:
        for r in csv.DictReader(f):
            if r['role']=='open' or args.controls:
                groups.setdefault(r['target'],[]).append(r)
    with gzip.open(args.out,'xt',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['target','i','j','length','role','fractional','triangle','solves','active_triangle_cols',
                     'no_missing_column_above_tolerance','assignment_s','triangle_geometry_s','packing_s'])
        for t,coords,d,_ in load_decoys(args.decoys):
            dd=np.stack([squareform(pdist(z))/d for z in coords])
            for r in groups.get(t,()):
                i,j=int(r['i']),int(r['j'])
                v=packed(dd[i],dd[j],args.rounds)
                if abs(float(r['fractional_upper'])-v[0])>1e-10 or v[1]+1e-10<float(r['known_lower']):
                    raise ArithmeticError((t,i,j,v))
                wr.writerow([t,i,j,coords.shape[1],r['role'],*v])
            f.flush()


if __name__=='__main__':
    main()
