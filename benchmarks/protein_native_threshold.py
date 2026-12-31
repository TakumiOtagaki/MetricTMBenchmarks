"""Can a prediction be superposed on at least one deposited conformer at 0.8?"""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.external_protein_graph import PairCover
from benchmarks.fractional_certified import table,features
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_quantized import GRID,UNIT,scale_upper


def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else p.open()) as f:return list(csv.DictReader(f))

def arrays(src,tag):
    x=np.load(src/f'{tag}_predictions.npz');y=np.load(src/f'{tag}_nmr.npz')
    reps=np.unique(x['geometry_class'],return_index=True)[1]
    z={k:np.concatenate((x[k][reps],y[k])) for k in ('coords','decimals','coarse')}
    return reps,z

def initial(src,dest):
    nearest=read(dest/'nearest_deposition.csv')
    for path in sorted(src.glob('*_predictions.npz')):
        tag=path.stem.split('_')[0];reps,z=arrays(src,tag)
        witnesses={int(r['prediction']):r for r in nearest if r['target']==tag}
        n=len(reps);L=z['coarse'].shape[1];edges=full_edges(L);a,b=edges.T
        f=features(z['coarse'],edges);lookup=table(int(f.max()),scale_upper(L,True,GRID),8)
        matrix=np.zeros((L,L),dtype=np.int64)
        with gzip.open(dest/(tag+'_native_base.csv.gz'),'xt') as stream:
            w=csv.writer(stream,lineterminator='\n')
            w.writerow('prediction deposited_model upper_num upper_den excluded seconds'.split())
            for i,k in enumerate(reps):
                if Fraction(witnesses[k]['witnessed_TM_floor12'])>=Fraction(4,5):continue
                for j in range(n,len(f)):
                    tick=perf_counter();matrix[a,b]=matrix[b,a]=lookup[np.abs(f[i]-f[j])//8]
                    rr,cc=linear_sum_assignment(matrix,maximize=True)
                    u=1-Fraction(int(matrix[rr,cc].sum()),2*L*UNIT)
                    w.writerow([k,j-n+1,u.numerator,u.denominator,int(u<Fraction(4,5)),perf_counter()-tick])
def certify(src,dest,tag,lib,nodes,prev):
    reps,z=arrays(src,tag);idx={int(k):i for i,k in enumerate(reps)}
    sol=PairCover(z,lib)
    settled={(int(r['prediction']),int(r['deposited_model'])) for p in prev for r in read(p) if r['excluded']=='1'}
    rows=read(dest/(tag+'_native_base.csv.gz'))
    with gzip.open(dest/f'{tag}_native_rigid{nodes}.csv.gz','xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('prediction deposited_model excluded rotations translations seconds limit depth'.split())
        for r in rows:
            i,j=int(r['prediction']),int(r['deposited_model'])
            if r['excluded']=='1' or (i,j) in settled:continue
            tick=perf_counter();flag,s=sol.query(sol.prepare(idx[i],len(reps)+j-1),Fraction(4,5),nodes,21)
            w.writerow([i,j,flag,s[0],s[1],perf_counter()-tick,nodes,21]);f.flush()

def group_gap(src,dest,tag,lib,nodes,floor,prior=()):
    rows=read(dest/(tag+'_native_base.csv.gz'))
    members=set(map(int,next(r['representative_local_models'] for r in read(dest/'prediction_cliques.csv')
                             if r['target']==tag and r['roster']=='distinct_geometries' and r['cutoff']=='80').split()))
    reps,z=arrays(src,tag);idx={int(k):i for i,k in enumerate(reps)}
    requested={(i,j) for i in members for j in range(1,len(z['coords'])-len(reps)+1)}
    supplied={(int(r['prediction']),int(r['deposited_model'])) for r in rows}
    if not requested<=supplied:
        raise ValueError('the base file omits a prediction with a deposited match; group-gap needs all group pairs')
    solver=PairCover(z,lib);cut=Fraction(floor,1000)
    prev={(int(r['prediction']),int(r['deposited_model'])) for path in prior for r in read(path)
          if int(r['excluded']) and Fraction(int(r['cutoff_num']),int(r['cutoff_den']))<=cut}
    file=dest/f'{tag}_group_{floor}_{nodes}.csv.gz'
    with gzip.open(file,'xt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('prediction deposited_model cutoff_num cutoff_den stage excluded rotations translations seconds'.split())
        for r in rows:
            i,j=int(r['prediction']),int(r['deposited_model'])
            if i not in members:continue
            if (i,j) in prev:continue
            if Fraction(int(r['upper_num']),int(r['upper_den']))<cut:
                w.writerow([i,j,cut.numerator,cut.denominator,'matching',1,0,0,0]);continue
            tick=perf_counter();flag,stats=solver.query(solver.prepare(idx[i],len(reps)+j-1),cut,nodes,23)
            w.writerow([i,j,cut.numerator,cut.denominator,'rigid',flag,stats[0],stats[1],perf_counter()-tick]);f.flush()

def group_summary(src,dest):
    nearest=read(dest/'nearest_deposition.csv')
    cliques=read(dest/'prediction_cliques.csv')
    with (dest/'group_nearest_TM.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target group_cutoff chosen_geometries deposited_conformers pair_count attained_lower prediction deposited_model tested_upper excluded_at_upper open_at_upper'.split())
        for entry in sorted({p.name.rsplit('_',1)[0] for p in dest.glob('*_group_*_*.csv.gz')}):
            tag,_,value=entry.split('_');bound=Fraction(int(value),1000)
            ids=set(map(int,next(r['representative_local_models'] for r in cliques if r['target']==tag
                                 and r['roster']=='distinct_geometries' and r['cutoff']=='80').split()))
            n=np.load(src/(tag+'_nmr.npz'))['coords'].shape[0]
            pairs={(i,j) for i in ids for j in range(1,n+1)}
            witnesses=[r for r in nearest if r['target']==tag and int(r['prediction']) in ids]
            best=max(witnesses,key=lambda r:Fraction(r['witnessed_TM_floor12']))
            excluded=set()
            for path in sorted(dest.glob(entry+'_*.csv.gz')):
                for r in read(path):
                    if Fraction(int(r['cutoff_num']),int(r['cutoff_den']))!=bound:
                        raise ArithmeticError('group upper does not match its recorded cutoff')
                    ij=int(r['prediction']),int(r['deposited_model'])
                    if ij not in pairs:raise ArithmeticError('unexpected member or deposition')
                    if int(r['excluded']):excluded.add(ij)
            if not pairs-excluded and bound<=Fraction(best['witnessed_TM_floor12']):
                raise ArithmeticError('upper bound below attained score')
            w.writerow([tag,80,len(ids),n,len(pairs),best['witnessed_TM_floor12'],best['prediction'],
                        best['witnessed_TM_deposited'],str(bound),len(excluded),len(pairs-excluded)])


def summarize(src,dest):
    nearest=read(dest/'nearest_deposition.csv')
    cliques={r['target']:set(map(int,r['representative_local_models'].split())) for r in read(dest/'prediction_cliques.csv') if r['roster']=='distinct_geometries' and r['cutoff']=='80'}
    with (dest/'native_qualification.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('target pool_geometries inside_clique demonstrated_yes ruled_out_every_deposited open'.split())
        for tag,inside in sorted(cliques.items()):
            reps,z=arrays(src,tag);n=len(z['coords'])-len(reps)
            files=[dest/(tag+'_native_base.csv.gz'),*dest.glob(f'{tag}_native_rigid*.csv.gz')]
            excluded=set()
            for p in files:
                try:r=read(p)
                except EOFError:continue
                excluded.update((int(v['prediction']),int(v['deposited_model'])) for v in r if v['excluded']=='1')
            yes={int(r['prediction']) for r in nearest if r['target']==tag and Fraction(r['witnessed_TM_floor12'])>=Fraction(4,5)}
            for mode in (True,False):
                ids={int(k) for k in reps if (k in inside)==mode}
                no={k for k in ids if all((k,j) in excluded for j in range(1,n+1))}
                if no&yes:raise ArithmeticError('contradictory ideal pair classification')
                w.writerow([tag,len(ids),int(mode),len(yes&ids),len(no),len(ids-yes-no)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['initial','certify','summary','group-gap','group-summary'])
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('--target');p.add_argument('--library',type=Path)
    p.add_argument('--thousandths',type=int,default=785);p.add_argument('--nodes',type=int,default=6500);p.add_argument('--previous',type=Path,nargs='*',default=[]);a=p.parse_args()
    if a.action=='certify':certify(a.source,a.dest,a.target,a.library,a.nodes,a.previous)
    elif a.action=='group-gap':group_gap(a.source,a.dest,a.target,a.library,a.nodes,a.thousandths,a.previous)
    elif a.action=='group-summary':group_summary(a.source,a.dest)
    elif a.action=='initial':initial(a.source,a.dest)
    else:summarize(a.source,a.dest)
