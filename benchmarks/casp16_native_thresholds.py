"""Certify decision thresholds against the experimental structures of seven CASP16 RNAs."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_best_deep import read,microsites
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.casp16_rank_summary import TARGETS,table
from benchmarks.casp16_relative import load_relative
from benchmarks.fractional_positive_audit import d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.md_common_quartet import matrix
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.stationary_cover import rotate_grid


def pose_score(x,y,q,t,d):
    # x and y are exact 10^-6-A source coordinates. The stored translation
    # uses 10^-4 A; the rotation is the rational quaternion specified by q.
    norm,m=matrix(q)
    errors=x.astype(object)@m+(100*t.astype(object)-y)*norm
    scale=d.numerator**2*(10**6*norm)**2
    squared=np.sum(errors**2,axis=1)*d.denominator**2
    return Fraction(sum(10**15*scale//(scale+z) for z in squared),len(x)*10**15)


def run(args):
    solver=load_relative(args.library)
    with args.output.open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('target model displayed tau_percent label stage pose_low_num pose_low_den upper_num upper_den representative rotations translations'.split())
        for target in TARGETS:
            if args.models and not any(model.startswith(target+'TS') for model in args.models):continue
            scores=args.results/('casp16_pose.csv' if target.startswith('R126') else 'casp16_ribozyme.csv')
            rows,source,y=read(args.root,scores,target)
            y=microsites(y);L=len(y)
            bounds={r['model']:r for r in table(args.results/f'casp16_best_{target}.csv')}
            if rows.keys()!=bounds.keys():raise ValueError('incompatible rank roster')
            d=Fraction(d_lower(L,False,10**12),10**12)
            yf=y/10**6
            _,_,v=np.linalg.svd(yf-yf.mean(axis=0),full_matrices=False)
            basis=v.T.copy()
            if np.linalg.det(basis)<0:basis[:,-1]*=-1
            orientation=Rotation.from_quat([3,5,7,19]).as_matrix()
            centered_y=y.astype(object)*L-y.sum(axis=0)
            previous={}
            for name,row in sorted(rows.items()):
                if args.models and name not in args.models:continue
                x=microsites(source[name]);xf=x/10**6
                key=proper_key(x)
                q=np.array([int(row['q'+s]) for s in 'xyzw'])
                t=np.array([int(row['t'+s]) for s in 'xyz'])
                lo=pose_score(x,y,q,t,d)
                bound=bounds[name]
                hi=Fraction(int(bound['upper_num']),int(bound['upper_den']))
                if not Fraction(int(row['verified_lower_num']),int(row['verified_lower_den']))<=lo<=hi:
                    raise ValueError('inconsistent source interval')
                query=None
                for pct in sorted(args.thresholds):
                    tau=Fraction(pct)/100
                    stats=np.zeros(4,np.int64)
                    rep=name
                    if lo>=tau:label,stage='A','pose'
                    elif hi<tau:label,stage='R','matching'
                    elif (key,pct) in previous:
                        label,rep=previous[key,pct];stage='congruent'
                    else:
                        if query is None:
                            r=Rotation.from_quat(q).as_matrix()
                            z=xf@r+t/10000.-yf
                            w=np.rint(1024/(1+np.square(z/float(d)).sum(axis=1))**2).astype(np.int64)
                            for scale in (150000,100000,50000,25000,10000):
                                if scale_upper(L,False,scale)>10**6:continue
                                a=rotate_grid(x.astype(object)*L-x.sum(axis=0),L*10**6,r@basis@orientation,scale)
                                b=rotate_grid(centered_y,L*10**6,basis,scale)
                                if max(np.abs(a).max(),np.abs(b).max())<=10**7:break
                            else:raise ValueError('source outside supported range')
                            query=(a,b,np.zeros_like(a),scale,w,min(2**62,weighted_floor(a,b,w)))
                        a,b,zero,scale,w,floor=query
                        flag=solver(a,b,zero,L,d_lower(L,False,scale),scale_upper(L,False,scale),
                                    args.nodes,args.depth,stats,tau.numerator,tau.denominator,w,floor)
                        if flag not in (0,1) or stats[2]:raise ArithmeticError('invalid absolute cover')
                        label,stage=('R','stationary') if flag else ('U','budget')
                    if label!='U':
                        old=previous.setdefault((key,pct),(label,rep))
                        if old[0]!=label:raise ValueError('conflicting labels for congruent models')
                    writer.writerow([target,name,row['official'],pct,label,stage,lo.numerator,lo.denominator,
                                     hi.numerator,hi.denominator,rep,*stats[:2]])
                stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','results','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--thresholds',type=Fraction,nargs='+',default=[80],help='Positive percentages from 10 through strictly below 100, integers or rational.')
    p.add_argument('--models',nargs='*')
    p.add_argument('--nodes',type=int,default=12000)
    p.add_argument('--depth',type=int,default=22)
    args=p.parse_args()
    if any(not 10<=v<100 or (Fraction(v)/100).denominator>10**6 for v in args.thresholds):
        p.error('unsupported cutoff')
    run(args)
