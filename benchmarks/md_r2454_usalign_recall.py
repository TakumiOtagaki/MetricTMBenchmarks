"""Measure fixed-correspondence US-align recall on exact R2454 positives in both directions."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
import json
import re
import resource
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from benchmarks.fractional_positive_audit import fit_rt
from benchmarks.md_r2454_adaptive_edges import radius_score
from benchmarks.test_split import sites


SEQUENCE='GGGCCAUGGGAUGGGAUCUGGG'
DEN=22*10**12


def align(binary,p1,p2,matrix):
    proc=subprocess.run([binary,p1,p2,'-TMscore','1','-mol','RNA','-m',matrix],text=True,capture_output=True,check=True)
    if proc.stdout.count(SEQUENCE.lower())!=2 or 'Aligned length= 22,' not in proc.stdout:
        raise ValueError('US-align changed correspondence')
    matches=re.findall(r'TM-score= ([0-9.]+) \(normalized by length of Structure_[12]: L=22, d0=0.60\)',proc.stdout)
    if len(matches)!=2 or matches[0]!=matches[1]:raise ValueError('Unexpected US-align normalization')
    values=np.array([list(map(float,row.split()[1:])) for row in matrix.read_text().splitlines()
                     if re.match(r'^[012]\s',row)])
    if values.shape!=(3,4):raise ValueError('Missing US-align transform')
    return int(Decimal(matches[0])*10**5),values[:,1:].T.copy(),values[:,0].copy()


def refine(x,y,rot,shift):
    start=x@rot+shift[:,None,:];v=sites(start,y,.6)
    results={}
    for n in range(1,11):
        r,t,z=fit_rt(x,y,v[:,:,None]**2);v=sites(z,y,.6)
        if n in (1,10):results[n]=r.copy(),t.copy()
    return results


def run(a):
    clock=perf_counter();cpu=process_time()
    with np.load(a.source) as z:ids=z['model_id'];raw=z['raw_decimal'].astype(object);unit=z['raw_unit'];xyz=z['raw_decimal']/unit[:,None,None]
    with np.load(a.graph) as z:
        np.testing.assert_array_equal(ids,z['id']);state=z['state']
    if np.any(state==0):raise ValueError('Need a completed threshold graph')
    first=np.arange(len(ids),dtype=np.int64);first=len(ids)*first-first*(first+1)//2
    fl=np.flatnonzero(state==1)
    i=np.searchsorted(first,fl,side='right')-1;j=i+1+fl-first[i]
    if not np.all(unit[np.r_[i,j]]==1000):raise ValueError('PDB would round at least one input coordinate')
    binary=a.binary.resolve()
    rots=np.empty((2,len(i),3,3));trans=np.empty((2,len(i),3));printed=np.empty((2,len(i)),np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);matrix=root/'matrix'
        pdb={}
        for ix in np.unique(np.r_[i,j]):
            p=root/f'{ids[ix]}.pdb';pdb[ix]=p
            with p.open('w') as f:
                for k,(res,(x,y,z)) in enumerate(zip(SEQUENCE,xyz[ix]),1):
                    f.write(f"ATOM  {k:5d}  C3' {res:>3} A{k:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
                f.write('END\n')
        written=perf_counter()
        for k,(left,right) in enumerate(zip(i,j)):
            for rev in [0,1]:
                h,l=(right,left) if rev else (left,right)
                score,r,t=align(binary,pdb[h],pdb[l],matrix)
                if rev:r,t=r.T.copy(),-t@r.T
                rots[rev,k]=r;trans[rev,k]=t;printed[rev,k]=score
    done=perf_counter()
    methods=['USalign forward','USalign reverse','Kabsch','Kabsch + 1','Kabsch + 10','USalign forward + 1','USalign forward + 10','USalign reverse + 1','USalign reverse + 10']
    sc=np.empty((len(i),len(methods)),np.int64)
    with gzip.open(a.folder/'usalign_reference_poses.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['flat','archive_i','archive_j','direction','reported_1e5','score_floor','score_den','qx','qy','qz','qw','tx_1e8','ty_1e8','tz_1e8'])
        for off in range(0,len(i),256):
            b=slice(off,off+256);xx,yy=xyz[i[b]],xyz[j[b]]
            r,t,_=fit_rt(xx,yy,np.ones((1,22,1)))
            refs=[(rots[0,b],trans[0,b]),(rots[1,b],trans[1,b]),(r,t)]
            poses=[*refs,*refine(xx,yy,r,t).values(),*refine(xx,yy,*refs[0]).values(),*refine(xx,yy,*refs[1]).values()]
            for m,(rs,ts) in enumerate(poses):
                for k,(aa,bb) in enumerate(zip(i[b],j[b])):
                    val,den,q,s=radius_score(raw[aa],unit[aa],raw[bb],unit[bb],rs[k],ts[k])
                    if den!=DEN:raise ValueError('Unexpected source precision')
                    sc[off+k,m]=val
                    if m<2:w.writerow((fl[off+k],ids[aa],ids[bb],['forward','reverse'][m],printed[m,off+k],val,den,*q,*s))
    with gzip.open(a.folder/'usalign_reference_scores.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['archive_i','archive_j','score_den',*methods])
        w.writerows((ids[left],ids[right],DEN,*v) for left,right,v in zip(i,j,sc))
    with (a.folder/'usalign_reference_recall.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['tau','true_qualifying','method','attained','missed'])
        for pct,truth in [(80,len(i)),(90,4),(91,1)]:
            for m,name in enumerate(methods):
                got=int(np.sum(100*sc[:,m]>=pct*DEN))
                if got>truth:raise ArithmeticError('Feasible pose contradicts independent truth')
                w.writerow((pct/100,truth,name,got,truth-got))
            for name,vals,den in [('USalign reported forward',printed[0],10**5),
                                   ('USalign reported reverse',printed[1],10**5),
                                   ('best of both USalign output poses',sc[:,:2].max(axis=1),DEN)]:
                got=int(np.sum(100*vals>=pct*den));w.writerow((pct/100,truth,name,got,truth-got))
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    meta=dict(input_pairs=len(i),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
              command='-TMscore 1 -mol RNA -m matrix',aligned_length=22,scale_angstrom=.6,
              processes=2*len(i),printed_minus_pose_max_abs=float(np.max(abs(printed.T/10**5-sc[:,:2]/DEN))),
              reported_equal_080_5dec=[int((row==80000).sum()) for row in printed],
              source_prepare_s=written-clock,both_directions_with_process_and_parse_s=done-written,
              child_cpu_s=child.ru_utime+child.ru_stime,total_parent_cpu_s=process_time()-cpu,total_wall_s=perf_counter()-clock)
    (a.folder/'usalign_reference_summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','graph','binary','folder'):p.add_argument(k,type=Path)
    run(p.parse_args())
