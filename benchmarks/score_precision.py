"""Certified attainable score and upper cutoff from original decimal R2454 files."""
import argparse
import csv
import re
import tarfile
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.curvature_catalogue import call
from benchmarks.fractional_source_grids import check_archive
from benchmarks.weight_pose_probe import direct_scores,local


def source_pair(archive,i,j):
    check_archive('R2454',archive)
    wanted={i,j};traces={}
    seq='GGGCCAUGGGAUGGGAUCUGGG'
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            match=re.fullmatch(r'R2454_all_cifs/Model_(\d+)_[^/]+\.cif',member.name)
            if not match or int(match[1]) not in wanted:continue
            raw=tar.extractfile(member).read().decode().splitlines()
            fields=[line.split('.',1)[1] for line in raw if line.startswith('_atom_site.')]
            needed=['group_PDB','label_atom_id','label_seq_id','label_comp_id','label_asym_id',
                    'label_alt_id','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']
            pos=[fields.index(name) for name in needed]
            trace={}
            for line in raw:
                if not line.startswith('ATOM '):continue
                cells=line.split()
                if len(cells)!=len(fields):raise ValueError('unsupported CIF atom row')
                _,atom,residue,base,chain,alt,model,*coord=[cells[k] for k in pos]
                if atom.strip('"')!="C3'":continue
                residue=int(residue)
                if chain!='A' or alt!='.' or model!='1' or residue in trace or seq[residue-1]!=base:
                    raise ValueError('unexpected C3-prime correspondence')
                trace[residue]=[Fraction(s) for s in coord]
            if sorted(trace)!=list(range(1,len(seq)+1)):raise ValueError('incomplete trace')
            traces[int(match[1])]=np.asarray([trace[k] for k in sorted(trace)],dtype=object)
            if set(traces)==wanted:break
    if set(traces)!={i,j}:raise ValueError('model missing')
    units=1000000
    out=[]
    for k in (i,j):
        scaled=traces[k]*units
        if not all(z.denominator==1 for z in scaled.ravel()):raise ValueError('not exactly on 1e-6 angstrom lattice')
        out.append(np.array(scaled,dtype=np.int64))
    with np.load('/tmp/metrictm-md/R2454_full_grids.npz') as f:
        ids=f['model_id'];cached=f['fine']
        for key,array in zip((i,j),out):
            np.testing.assert_array_equal(cached[int(np.flatnonzero(ids==key)[0])],array)
    return out[0],out[1],units


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('i',type=int)
    p.add_argument('j',type=int)
    p.add_argument('--archive',type=Path,default=Path('/tmp/metrictm-consensus-ref/R2454.tar.gz'))
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature-cutoff.so'))
    p.add_argument('--anchors',action='store_true',help='certify initial per-site ranges at the attained lower')
    p.add_argument('--stationary',action='store_true')
    p.add_argument('--joint',action='store_true')
    p.add_argument('--cap',type=int,default=20000)
    p.add_argument('--digits',type=int,nargs='*',default=[],help='try finer decimal upper brackets, using rational cutoffs of denominator at most one million')
    p.add_argument('--increments',type=int,nargs='+',default=[1000,100,20,10,5,2,1],
                   help='upper cutoff minus floor of attained score, in millionths')
    a=p.parse_args()
    begin=perf_counter()
    x,y,units=source_pair(a.archive,a.i,a.j);d=3*units//5
    ready=perf_counter()
    fn=load_kernel(a.lib,True)
    low,(w,q),starts,iters=local(x,y,d,31*a.i+a.j,4,1,1)
    direct=direct_scores(x.astype(object),y.astype(object),d,w,q)
    true=sum(Fraction(s,t) for s,t in direct)/len(x)
    if low>10**12*len(x)*true:raise ArithmeticError('incorrect local floor')
    low=Fraction(low,10**12*len(x));base=int(low*10**6)
    intervals={}
    anchor_s=0.
    if a.anchors:
        from benchmarks.anchor_envelope import single_anchor_curves,conditional_ranges
        from benchmarks.anchor_source import verify_curves,recover_bounds
        anchor_start=perf_counter()
        anchor_tau=Fraction(base,10**6)
        inc,exc,_=single_anchor_curves(x/d,y/d,a.i*10007+a.j)
        lo,hi,_=conditional_ranges(inc,exc,512,float(anchor_tau))
        ic,ec,_,_=verify_curves(x,y,inc,exc,d,a.i*10007+a.j)
        l,h=recover_bounds(ic,ec,d,512,lo,hi,anchor_tau.numerator,anchor_tau.denominator)
        if any(u>v for u,v in zip(l,h)):raise ArithmeticError('anchor pruning contradicted the feasible parent score')
        intervals=dict(lo=np.array(l,np.int64),hi=np.array(h,np.int64),bins=512)
        anchor_s=perf_counter()-anchor_start
    with a.out.open('x') as f:
        out=csv.writer(f)
        out.writerow('archive_i archive_j units exact_lattice source_s local_s anchor_s attained_lower weights quaternion threshold_num threshold_den cap decision nodes seconds running_upper'.split())
        out.writerow([a.i,a.j,units,1,ready-begin,perf_counter()-ready-anchor_s,anchor_s,str(low),' '.join(map(str,w)),
                      ' '.join(map(str,q)),'','',0,'feasible',0,0,'1'])
        f.flush();upper=Fraction(1)
        trials=[Fraction(base+step,10**6) for step in a.increments]
        for digits in a.digits:
            scale=10**digits
            candidate=Fraction(int(scale*low)+1,scale).limit_denominator(10**6)
            if candidate>low:trials.append(candidate)
        for cut in dict.fromkeys(trials):
            if cut>1 or cut<=low:continue
            witness={}
            ans,n,sec,_=call(fn,x,y,d,d,a.cap,rounding=0,witness=witness,cutoff=cut,adaptive=3 if a.joint else (2 if a.stationary else 1),**intervals)
            if ans=='R':upper=min(upper,cut)
            if ans=='A':low=max(low,Fraction(witness['lower']))
            out.writerow([a.i,a.j,units,1,0,0,0,str(low),witness.get('weights',''),witness.get('quaternion',''),
                          cut.numerator,cut.denominator,a.cap,ans,n,sec,str(upper)])
            f.flush()
            if ans=='U':break


if __name__=='__main__':main()
