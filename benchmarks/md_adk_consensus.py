"""Verify a common pose for every pair of frames in each largest contiguous AdK group."""
import argparse
import csv
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.md_adk_source import direct_trace,DYADIC,scale_interval
from benchmarks.md_common_quartet import matrix
from benchmarks.remaining_poses import poses


def align(x,reference,d):
    rotations=[];translations=[]
    for frame in x:
        weights=np.ones((1,len(frame)))
        for _ in range(18):
            r,t=poses(frame,reference,weights)
            delta=(frame@r[0]+t[0]-reference)/d
            weights=(1+np.square(delta).sum(axis=1,keepdims=False)[None])**-2
        rotations.append(r[0]);translations.append(t[0])
    return np.array(rotations),np.array(translations)


def propose(x,i,j,tau,d):
    center=x[len(x)//2]
    idx=np.zeros(len(i))
    best=-np.inf
    for trial in range(25):
        if trial==1:center=x[0]
        if trial==2:center=x[-1]
        rot,trans=align(x,center,d)
        placed=x@rot+trans[:,None,:]
        for k in range(0,len(i),100):
            b=slice(k,k+100)
            sq=np.square((placed[i[b]]-placed[j[b]])/d).sum(axis=2)
            idx[b]=(1/(1+sq)).mean(axis=1)
        worst=int(idx.argmin())
        if idx[worst]>best:
            best=idx[worst];r_best,t_best=rot.copy(),trans.copy()
        if best>tau+1e-6:
            break
        # Refit every frame to a midpoint between the two least compatible
        # placements. Their limiting pair receives its own optimized rigid fit.
        a,b=i[worst],j[worst]
        direct_r,direct_t=align(x[a:a+1],placed[b],d)
        midpoint=(x[a]@direct_r[0]+direct_t[0]+placed[b])/2
        center=midpoint if trial%3==0 else (center+midpoint)/2
    return r_best,t_best,float(best)


def common_grid(source,rot,trans,unit):
    quat=tuple(map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**10)))
    shift=tuple(map(int,np.rint(trans*10**8)))
    n,m=matrix(quat)
    den=DYADIC*n*10**8
    numer=(source@m*10**8+np.array(shift,dtype=object)*(DYADIC*n))*unit
    k,r=numer//den,numer%den
    grid=k+(2*r>den)+((2*r==den)&(k%2==1))
    return np.asarray(grid,dtype=np.int64),(*quat,*shift,10**8)


def compare(a,b,d_lo):
    diff=a-b
    if int(np.abs(diff).max())>10**9:
        raise OverflowError('squared displacement exceeds the supported range')
    square=np.einsum('ij,ij->i',diff,diff)
    # Norm of relative rounding error is at most sqrt(3) grid units.
    # floor_root(sq) + 3 strictly exceeds the true norm in grid units.
    site_floor=sum(10**12*d_lo**2//(d_lo**2+(isqrt(int(s))+3)**2) for s in square)
    return site_floor,len(a)*10**12


def run(source,cache,output):
    coords,raw,_=direct_trace(source,cache)
    unit=10**6
    d_lo,d_hi=scale_interval(unit)
    d=(d_lo+d_hi)/(2*unit)
    with (output/'graph_summary.csv').open() as f:
        groups=list(csv.DictReader(f))
    poses_rows=[];score_rows=[];summary=[]
    for row in groups:
        tau=int(row['tau_percent'])
        if int(row['undecided']):
            raise ValueError('Need a complete threshold graph')
        candidates=[]
        for interval in row['contiguous_frame_ranges'].split():
            start,stop=map(int,interval.split('-'))
            if stop-start+1!=int(row['largest_certified_clique']):
                raise ArithmeticError('The contiguous group must attain the graph maximum')
            ids=list(range(start,stop+1))
            i,j=np.triu_indices(len(ids),1)
            rot,trans,float_lower=propose(coords[ids],i,j,tau/100,d)
            candidates.append((float_lower,start,stop,ids,i,j,rot,trans))
            if float_lower>tau/100+1e-6:break
        float_lower,start,stop,ids,i,j,rot,trans=max(candidates,key=lambda x:x[0])
        placed=[]
        for k,frame in enumerate(ids):
            g,pose=common_grid(raw[frame],rot[k],trans[k],unit)
            placed.append(g)
            poses_rows.append((tau,frame,*pose))
        lower=None
        for a,b in zip(i,j):
            num,den=compare(placed[a],placed[b],d_lo)
            score_rows.append((tau,ids[a],ids[b],num,den))
            if lower is None or num<lower[0]:
                lower=(num,den,ids[a],ids[b])
        num,den,a,b=lower
        if num/den>float_lower+1e-8:
            raise ArithmeticError('Inverted rational check')
        summary.append((tau,start,stop,len(ids),len(i),num,den,a,b,int(100*num>=tau*den)))
    def save(name,header,rows):
        with (output/name).open('w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(header.split());w.writerows(rows)
    save('common_poses.csv','tau_percent frame qx qy qz qw tx ty tz translation_den',poses_rows)
    save('common_scores.csv','tau_percent i j lower_num lower_den',score_rows)
    save('common_summary.csv','tau_percent first last members pairs minimum_lower_num lower_den weakest_i weakest_j all_at_cutoff',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','cache','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.source,a.cache,a.output)
