"""Bound each retained high R2454 score and replay its attainable lower limit on CIF decimals."""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_source_grids import archived_decimals


def extract(a):
    with a.retained.open() as f:
        ids={r[k] for r in csv.DictReader(f) if r['label']!='R' for k in ('model_i','model_j')}
    values={i:[[str(v) for v in row] for row in x] for i,x in archived_decimals('R2454',a.archive,ids)}
    if set(values)!=ids:raise ValueError('missing source model')
    with a.output.open('x') as f:json.dump(values,f)


def bracket(a):
    from benchmarks.casp16_relative import load_relative
    from benchmarks.md_r2454_reorient import exact_grid
    from benchmarks.md_verify_quartet import place,score
    from benchmarks.remaining_poses import poses
    from benchmarks.rigid_quadratic import weighted_floor
    with a.retained.open() as f:rows=[r for r in csv.DictReader(f) if r['label']!='R']
    data=json.loads(a.source.read_text())
    fn=load_relative(a.library)
    with a.output.open('x') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('model_i model_j replayed_initial_lower improved_lower_floor12 upper_strict grid_units qx qy qz qw tx ty tz translation_den rotations translations'.split())
        for row in rows:
            x,y=[np.array([[Fraction(v) for v in p] for p in data[row[k]]],dtype=object) for k in ('model_i','model_j')]
            row['translation_den']=10**6
            previous=score(place(row,x),y)
            if previous<Fraction(int(row['lower_num']),int(row['lower_den'])):raise ArithmeticError('source witness failed')
            xf,yf=x.astype(float),y.astype(float)
            w=np.ones((1,len(x)))
            for _ in range(100):
                R,t=poses(xf,yf,w)
                z=(xf@R[0]+t[0]-yf)/.6
                w=(1+(z*z).sum(axis=1)[None,:])**-2
            q=np.rint(Rotation.from_matrix(R[0]).as_quat()*1e9).astype(np.int64)
            shift=np.rint(t[0]*1e9).astype(np.int64)
            proposal=dict(zip('qx qy qz qw tx ty tz translation_den'.split(),[*q,*shift,10**9]))
            value=score(place(proposal,x),y)
            if previous>value:
                proposal=row
                value=previous
            floor12=int(value*10**12)
            _,_,axes=np.linalg.svd(yf-yf.mean(axis=0),full_matrices=False)
            basis=axes.T.copy()
            if np.linalg.det(basis)<0:basis[:,-1]*=-1
            shift_axis=Rotation.from_quat([3,5,7,19]).as_matrix()
            for units in (1000000,800000,600000,500000,400000,300000):
                gx,_=exact_grid(x,R[0]@basis@shift_axis,units)
                gy,_=exact_grid(y,basis,units)
                if max(abs(gx).max(),abs(gy).max())<=10**7:break
            else:raise ValueError('out of grid range')
            weights=np.rint(1024*w[0]).astype(np.int64)
            sse=min(2**62,weighted_floor(gx,gy,weights))
            up=None
            visits=np.zeros(2,np.int64)
            for margin in (1000,100,20,5,2,1):
                tau=Fraction(int(value*10**6)+margin,10**6)
                if tau>=1:continue
                stats=np.zeros(4,np.int64)
                got=fn(gx,gy,np.zeros_like(gx),len(x),units*3//5,units*3//5,a.nodes,a.depth,stats,
                       tau.numerator,tau.denominator,weights,sse)
                if got not in (0,1) or stats[2]:raise ArithmeticError('invalid absolute score cover')
                visits+=stats[:2]
                if not got:break
                up=tau
            out.writerow([row['model_i'],row['model_j'],int(previous*10**12),floor12,str(up or ''),units,
                          *[proposal[k] for k in 'qx qy qz qw tx ty tz translation_den'.split()],*visits]);f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='step',required=True)
    e=s.add_parser('extract')
    for k in ('archive','retained','output'):e.add_argument(k,type=Path)
    b=s.add_parser('bracket')
    for k in ('source','retained','library','output'):b.add_argument(k,type=Path)
    b.add_argument('--nodes',type=int,default=40000)
    b.add_argument('--depth',type=int,default=24)
    a=p.parse_args()
    if a.step=='extract':extract(a)
    else:bracket(a)
