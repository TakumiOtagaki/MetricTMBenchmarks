"""Single-pass fixed-cutoff timing from coordinates, without previously proved pair labels."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter,process_time

import numpy as np
from benchmarks.external_protein_graph import PairCover,bracket,intervals

def run(src,out,lib,roster,cutoff,cap,depth,target=None):
    cut=Fraction(cutoff,100)
    label=(target+'_' if target else '')+roster
    with (out/(label+'_single_cutoff.csv')).open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('pool cutoff all_pairs initial_positive initial_negative resolved_negative open prep_and_initial_CPU_seconds cover_CPU_seconds total_CPU_seconds wall_seconds'.split())
        for p in sorted(src.glob((target or '*')+'_'+roster+'.npz')):
            start=perf_counter();cpu=process_time();cache=np.load(p)
            classes=cache['geometry_class'];n=len(classes)
            if roster=='nmr':
                if len(set(classes))!=n:raise ValueError('deposited timing requires distinct conformers')
                z=cache
            else:
                z={k:cache[k] for k in ('coords','coarse','fine','decimals')}
                # Both methods enumerate all file pairs, including exact copies.
                z['geometry_class']=np.arange(n)
            with TemporaryDirectory() as tmp:
                base=Path(tmp)/'brackets.csv.gz';intervals(z,base,(cutoff,))
                r=bracket(base);yes=neg=0;open_pairs=[]
                for e in r:
                    if Fraction(int(e['lower_num']),int(e['lower_den']))>=cut:yes+=1
                    elif Fraction(int(e['upper_num']),int(e['upper_den']))<cut:neg+=1
                    else:open_pairs.append((int(e['i']),int(e['j'])))
                middle=process_time();resolved=0
                if open_pairs:
                    solver=PairCover(z,lib)
                    for i,j in open_pairs:
                        closed,_=solver.query(solver.prepare(i,j),cut,cap,depth)
                        resolved+=closed
                end=process_time()
                if yes+neg+len(open_pairs)!=n*(n-1)//2:raise ValueError('pair count mismatch')
                w.writerow([p.stem,cutoff,n*(n-1)//2,yes,neg,resolved,len(open_pairs)-resolved,middle-cpu,end-middle,end-cpu,perf_counter()-start]);f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('src',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('library',type=Path);p.add_argument('--cutoff',type=int,default=80);p.add_argument('--nodes',type=int,default=25000);p.add_argument('--depth',type=int,default=22)
    p.add_argument('--roster',choices=['nmr','predictions'],default='nmr');p.add_argument('--target')
    a=p.parse_args();run(a.src,a.dest,a.library,a.roster,a.cutoff,a.nodes,a.depth,a.target)
