"""Compare nearly congruent submitted traces directly near the incumbent score."""
import argparse
import csv
import ctypes
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_best_deep import read,refined
from benchmarks.fractional_positive_audit import d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.md_common_quartet import matrix
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor


def exact_rotation(rot):
    q=tuple(map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**10)))
    den,mat=matrix(q)
    return q,np.array([[Fraction(int(v),den) for v in row] for row in mat],dtype=object)


def ticks(x,scale):
    return np.asarray([[round(v*scale) for v in r] for r in x],dtype=np.int64)


def load_relative(lib,margin=False):
    dll=ctypes.CDLL(str(lib.resolve()))
    fn=dll.rigid_rank_relative_margin if margin else dll.rigid_rank_relative
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,
                 ctypes.c_int,ptr,ctypes.c_int64,ctypes.c_int64,ptr,ctypes.c_int64]
    if margin:fn.argtypes+= [ctypes.c_int64]
    fn.restype=ctypes.c_int
    return fn


def run(a):
    rows,data,y=read(a.root,a.scores,a.target)
    with a.previous.open() as stream:prior=list(csv.DictReader(stream))
    top,={r['top_model'] for r in prior}
    cutoff,={Fraction(int(r['cutoff_num']),int(r['cutoff_den'])) for r in prior}
    competitors=sorted({r['representative'] for r in prior if r['decision']=='open'})
    if a.comparator or a.subject:
        if not (a.comparator and a.subject) or a.comparator==a.subject:raise ValueError('specify two distinct models')
        top=a.comparator;competitors=[a.subject]
    source=data[top];L=len(source)
    source=source-source.sum(axis=0)/L
    native=y
    y=native-native.sum(axis=0)/L
    _,_,axes=np.linalg.svd(y.astype(float),full_matrices=False)
    basis=axes.T.copy()
    if np.linalg.det(basis)<0:basis[:,-1]*=-1
    qy,my=exact_rotation(basis);yt=y@my
    fn=load_relative(a.library,margin=bool(a.margin_ticks))
    if a.margin_ticks:
        from benchmarks.casp16_rank_summary import exact_pose
        pose=next(row for row in prior if row['model']==top)
        lower=exact_pose(data[top],native,[int(pose[k]) for k in ('qx','qy','qz','qw')],
                         [Fraction(int(pose[k]),10**6) for k in ('tx','ty','tz')],
                         Fraction(d_lower(L,False,10**12),10**12))
        if lower<=cutoff+Fraction(a.margin_ticks,10**10):raise ValueError('insufficient incumbent margin')
    with a.output.open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('target incumbent competitor cutoff_num cutoff_den excluded rotations translations comparative_cells depth units node_budget translation_depth q_map_A_to_B q_grid_B q_grid_Y seconds'.split()+(['relative_margin_ticks_1e10'] if a.margin_ticks else []))
        for name in competitors:
            tick=perf_counter()
            b=data[name];b=b-b.sum(axis=0)/L
            # Compute the submitted A->B registration without the native. Any
            # rational rigid registration gives a valid comparator at every pose.
            rmap,_=poses(source.astype(float),b.astype(float),np.ones((1,L)))
            qab,ab=exact_rotation(rmap[0])
            _,_,r,w=refined(data[name],native,rows[name])
            initial=np.eye(3) if a.orientation=='identity' else Rotation.from_quat([3,5,7,19]).as_matrix()
            qb,rb=exact_rotation(r@basis@initial)
            bt=b@rb;delta=(source@ab-b)@rb
            for units in (100000,50000,25000,10000):
                xg,yg,diff=ticks(bt,units),ticks(yt,units),ticks(delta,1000*units)
                if max(abs(xg).max(),abs(yg).max())<=10**7 and abs(diff).max()<=10**6:break
            else:raise ValueError('geometries too different for the relative range')
            dlo,dhi=d_lower(L,False,units),scale_upper(L,False,units)
            Emin=min(2**62,weighted_floor(xg,yg,w))
            stats=np.zeros(4,np.int64)
            flag=fn(xg,yg,diff,L,dlo,dhi,a.nodes,a.depth,stats,cutoff.numerator,cutoff.denominator,w,Emin,*([a.margin_ticks] if a.margin_ticks else []))
            if flag not in (0,1):raise ValueError('invalid relative cover')
            writer.writerow([a.target,top,name,cutoff.numerator,cutoff.denominator,flag,*stats,units,a.nodes,a.depth,
                             ' '.join(map(str,qab)),' '.join(map(str,qb)),' '.join(map(str,qy)),perf_counter()-tick]+([a.margin_ticks] if a.margin_ticks else []))
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','scores','target','previous','library','output'):p.add_argument(key,type=str if key=='target' else Path)
    p.add_argument('--nodes',type=int,default=150000);p.add_argument('--depth',type=int,default=23)
    p.add_argument('--orientation',choices=['identity','interior'],default='identity')
    p.add_argument('--margin-ticks',type=int,default=0,help='required per-site mean advantage in units of 1e-10')
    p.add_argument('--comparator');p.add_argument('--subject')
    run(p.parse_args())
