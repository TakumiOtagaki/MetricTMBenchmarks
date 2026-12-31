"""Test the three preselected fixed-correspondence CASP16 display inversions."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_best_deep import read,refined
from benchmarks.casp16_rank_summary import exact_pose,canonical_floor
from benchmarks.casp16_relative import exact_rotation,load_relative,ticks
from benchmarks.fractional_positive_audit import d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.rigid_quadratic import weighted_floor


def run(a):
    with a.roster.open() as f:candidates=list(csv.DictReader(f))
    fn=load_relative(a.library)
    with a.output.open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('target model_a model_b displayed_a displayed_b lower_a lower_b tau_num tau_den b_excluded rotations translations depth units nodes translation_depth aqx aqy aqz aqw atx aty atz q_grid_B q_grid_Y seconds'.split())
        for c in candidates:
            if int(c['b_excluded'])!=0:
                if not a.also_control or c['target']!='R1262':continue
                c=c.copy()
                # This prespecified control tests the official ordering itself.
                for field in ('model_','displayed_'):
                    c[field+'a'],c[field+'b']=c[field+'b'],c[field+'a']
                for field in ('qx','qy','qz','qw','tx','ty','tz'):
                    c['a'+field],c['b'+field]=c['b'+field],c['a'+field]
            target=c['target'];t0=perf_counter()
            rows,source,y=read(a.root,a.scores,target)
            L=len(y);d=Fraction(d_lower(L,False,10**12),10**12)
            fitted={}
            for tag in ('a','b'):
                model=c['model_'+tag]
                # Both models get the same fit budget, using the saved order-audit
                # pose as an additional starting pose for robust reweighting.
                row={k:c[tag+k] for k in ['qx','qy','qz','qw','tx','ty','tz']}
                _,p,r,w=refined(source[model],y,row)
                q=list(map(int,p[:4]));tr=[Fraction(int(v),10**6) for v in p[4:]]
                val=exact_pose(source[model],y,q,tr,d)
                fitted[tag]=(val,p,r,w)
            loA,poseA,_,_=fitted['a'];loB,_,r,w=fitted['b']
            tau=Fraction(loA.numerator*10**6//loA.denominator,10**6)
            if a.bracket:
                above=-(-loB.numerator*10000//loB.denominator)
                tau=min(tau,Fraction(above,10000))
            name=c['model_b'];b=source[name]
            _,_,axes=np.linalg.svd(y.astype(float)-y.astype(float).mean(axis=0),full_matrices=False)
            basis=axes.T.copy()
            if np.linalg.det(basis)<0:basis[:,-1]*=-1
            S=Rotation.from_quat([3,5,7,19]).as_matrix() if a.orientation=='interior' else np.eye(3)
            qb,mb=exact_rotation(r@basis@S);qy,my=exact_rotation(basis)
            bt=(b-b.sum(axis=0)/L)@mb;yt=(y-y.sum(axis=0)/L)@my
            for units in (150000,100000,50000,25000,10000):
                xg,yg=ticks(bt,units),ticks(yt,units)
                if max(abs(xg).max(),abs(yg).max())<=10**7:break
            else:raise ValueError('grid extents')
            stats=np.zeros(4,np.int64)
            if loB>=tau:flag=-2
            else:
                Emin=min(2**62,weighted_floor(xg,yg,w))
                flag=fn(xg,yg,np.zeros_like(xg),L,d_lower(L,False,units),scale_upper(L,False,units),
                        a.nodes,a.depth,stats,tau.numerator,tau.denominator,w,Emin)
                if flag not in (0,1):raise ValueError('invalid pose cover')
            assert stats[2]==0  # absolute cutoff only; the comparison model equals the subject.
            writer.writerow([target,c['model_a'],name,c['displayed_a'],c['displayed_b'],canonical_floor(loA),canonical_floor(loB),
                             tau.numerator,tau.denominator,flag,*stats[:2],stats[3],units,a.nodes,a.depth,*poseA,
                             ' '.join(map(str,qb)),' '.join(map(str,qy)),perf_counter()-t0])
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','scores','roster','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--nodes',type=int,default=100000);p.add_argument('--depth',type=int,default=17)
    p.add_argument('--orientation',choices=('identity','interior'),default='interior')
    p.add_argument('--bracket',action='store_true',help='try an upper within 0.0001 of the competitor pose')
    p.add_argument('--also-control',action='store_true',help='test the official ordering for the R1262 control')
    run(p.parse_args())
