"""Construct one verified placement per CASP16 model in a maximum pairwise clique."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.casp16_consensus import load_first
from benchmarks.certificate_audit import scale_interval
from benchmarks.joint_consensus import fit_group,verify_group
from benchmarks.test_split import rna_scale


def cross(x,y):
    return [x[(k+1)%3]*y[(k+2)%3]-x[(k+2)%3]*y[(k+1)%3] for k in range(3)]


def rational_sites(grid,quats,shifts):
    aligned=[]
    for points,quaternion,translation in zip(grid,quats,shifts):
        q=[int(v) for v in quaternion]
        vector=[-v for v in q[:3]]
        n=sum(v*v for v in q)
        sites=[]
        for xyz in points:
            x=[int(v) for v in xyz]
            c=cross(vector,x)
            cc=cross(vector,c)
            sites.append([Fraction((x[k]+int(translation[k]))*n+2*(q[3]*c[k]+cc[k]),n) for k in range(3)])
        aligned.append(sites)
    return aligned


def exact_pose_bound(a,b,scale):
    # The deposited CASP16 PDB coordinates are integers in these grid units.
    # Sum separate downward-rounded rational score terms.
    unit=10**12
    total=0
    for p,q in zip(a,b):
        squared=sum((x-y)**2 for x,y in zip(p,q))
        total+=int(unit*scale**2//(scale**2+squared))
    return total,len(a)*unit


def run(root,manifest,summaries,out):
    with manifest.open() as f:
        roster={(r['target'],r['model']):(int(r['index']),r['sha256']) for r in csv.DictReader(f)
                if r['status']=='included'}
    with out.open('w',newline='') as summary, out.with_suffix('.poses.csv').open('w',newline='') as poses, out.with_suffix('.scores.csv').open('w',newline='') as scores:
        w,pw,sw=map(csv.writer,(summary,poses,scores))
        w.writerow('target trace_length models pairwise_clique_upper edges anchor_float source_min_num source_min_den joint_certified seconds'.split())
        pw.writerow('target model name sha256 qx qy qz qw tx ty tz'.split())
        sw.writerow('target model_i model_j checked_lower_num checked_lower_den exact_source_lower_num exact_source_lower_den'.split())
        for ref in summaries:
            with ref.open() as f:
                rows=list(csv.DictReader(f))
            for row in rows:
                target=row['target']
                start=perf_counter()
                source,_=load_first(root/'submissions'/(target+'.tar.gz'))
                members=row['members'].split()
                ids=[roster[target,name][0] for name in members]
                for name,i in zip(members,ids):
                    if source[i][:2]!=(name,roster[target,name][1]):
                        raise ValueError('source model identity mismatch')
                if len(set(ids))!=int(row['clique']) or len(ids)!=int(row['possible_size']):
                    raise ValueError('a verified maximum clique is required')
                grid=np.stack([source[i][2] for i in ids])
                length=grid.shape[1]
                lower_scale=scale_interval(length)[0]
                anchor,r,t=fit_group(grid/10000.,rna_scale(length))
                edges,quats,shifts=verify_group(grid,r,t,lower_scale)
                aligned=rational_sites(grid,quats,shifts)
                for i,q,s in zip(ids,quats,shifts):
                    pw.writerow([target,i,source[i][0],source[i][1],*q,*s])
                exact=[]
                for (i,j,lo,den),(a,b) in zip(edges,combinations(range(len(ids)),2)):
                    if (i,j)!=(a,b):
                        raise ValueError('unexpected group pair order')
                    num,div=exact_pose_bound(aligned[i],aligned[j],lower_scale)
                    if num*den<lo*div:
                        raise ValueError('independent original-coordinate replay weaker than first enclosure')
                    exact.append((num,div))
                    sw.writerow([target,ids[i],ids[j],lo,den,num,div])
                val,div=min(exact)
                w.writerow([target,length,len(ids),row['possible_size'],len(exact),anchor,val,div,
                            int(5*val>=4*div),perf_counter()-start])
                for f in (summary,poses,scores):
                    f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('summaries',type=Path,nargs='+')
    a=p.parse_args()
    run(a.root,a.manifest,a.summaries,a.out)
