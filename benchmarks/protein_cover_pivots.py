"""Select a small number of cutoff queries by the number of neighboring intervals they could tighten."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import numpy as np

from benchmarks.external_protein_graph import PairCover
from benchmarks.protein_score_transfer import P,add_upper,initial,prepare,read_prior

def run(src,base,lib,cuts,limit,nodes):
    z=np.load(src);reps,idx,raw,upper,cost,du,mult=prepare(z,base);lo,hi=initial(raw,upper,cost,du,'both')
    prior=[Path(str(p)[:-5]) for p in base.parent.glob(base.name+'.p*.csv.gz.time')]
    for row in read_prior(prior):
        if int(row['excluded']):
            i,j=[idx[int(row[k])] for k in ('i','j')]
            hi=add_upper(hi,cost,du,i,j,int(row['cutoff_ticks']),'both')
    solver=PairCover(z,lib);ii,jj=np.triu_indices(len(lo),1);tested=set()
    def unresolved(v):
        return np.array([(lo[ii,jj]<t)&(t<=v[ii,jj]) for t in cuts])
    initial_counts=unresolved(hi).sum(axis=1);start=perf_counter();rng=np.random.default_rng(702082)
    out=base.with_suffix('.pgreedy.csv.gz');log=base.with_suffix('.pivot-selection.csv')
    with gzip.open(out,'xt') as f,log.open('x') as note:
        w=csv.writer(f,lineterminator='\n');w.writerow('i j cutoff_ticks excluded rotations translations depth seconds work_limit translation_depth'.split())
        details=csv.writer(note,lineterminator='\n');details.writerow(['source_i','source_j','possible_gain','confirmed_gain','remaining_cutoff_decisions'])
        for _ in range(limit):
            mask=unresolved(hi);choices=np.flatnonzero(mask.any(0))
            if not len(choices):break
            choices=rng.choice(choices,min(100,len(choices)),replace=False)
            best=(-1,0,None,None,None)
            for k in choices:
                i,j=int(ii[k]),int(jj[k]);rad=np.minimum(cost[ii,i]+cost[j,jj],cost[ii,j]+cost[i,jj])
                floor=int(lo[i,j]);highest=int(min(t for u,t in enumerate(cuts) if mask[u,k]))
                for h in set(min(highest-1,floor+v) for v in (5000,15000,30000)):
                    if h<=floor or (i,j,h) in tested:continue
                    gain=sum(np.count_nonzero(mask[u]&(h+rad<t)) for u,t in enumerate(cuts))
                    key=(gain,h-floor,i,j,h)
                    if key>best:best=key
            possible,_,i,j,h=best
            if possible<2:break
            tested.add((i,j,h));tic=perf_counter();flag,stat=solver.query(solver.prepare(reps[i],reps[j]),Fraction(h,P),nodes,22)
            w.writerow([reps[i],reps[j],h,flag,*stat[[0,1,3]],perf_counter()-tic,nodes,22]);f.flush()
            if flag:hi=add_upper(hi,cost,du,i,j,h,'both')
            left=unresolved(hi).sum();details.writerow([reps[i],reps[j],possible,mask.sum()-left,left]);note.flush()
    with Path(str(out)+'.time').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['wall_seconds','initial_unknowns','final_unknowns','queries'])
        w.writerow([perf_counter()-start,int(initial_counts.sum()),int(unresolved(hi).sum()),len(tested)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('base',type=Path);p.add_argument('library',type=Path)
    p.add_argument('--cuts',type=int,nargs='+',required=True);p.add_argument('--limit',type=int,default=32);p.add_argument('--nodes',type=int,default=4000)
    a=p.parse_args();run(a.source,a.base,a.library,[v*10000 for v in a.cuts],a.limit,a.nodes)
