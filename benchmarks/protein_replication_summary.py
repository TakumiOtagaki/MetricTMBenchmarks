"""Reconcile native and predicted protein graphs and replay closest-pair witnesses."""
import argparse
import csv
import gzip
import os
from contextlib import contextmanager
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.casp16_rank_summary import exact_pose
from benchmarks.consensus_bounds import maximum_clique
from benchmarks.closest_protein_replay import canonical_floor
from benchmarks.external_protein_graph import CUTS, bracket, groups_for
from benchmarks.fractional_positive_audit import FINE,d_lower
from benchmarks.protein_score_transfer import P,add_upper,initial,prepare


@contextmanager
def output(path):
    """Publish a complete CSV only after its replacement is closed."""
    pending=path.with_name(path.name+f'.partial-{os.getpid()}')
    try:
        with (gzip.open(pending,'wt') if path.suffix=='.gz' else pending.open('w')) as f:
            yield f
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else p.open()) as f:return list(csv.DictReader(f))


def rational(r,key):return Fraction(int(r[key+'_num']),int(r[key+'_den']))


def rankings(source,dest):
    with output(dest/'closest.csv') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('system pool models sites geometry_classes exact_duplicates tm_i tm_j tm_name_i tm_name_j exact_witness_floor12 rank_contenders_after_cover rmsd_i rmsd_j rmsd_name_i rmsd_name_j rmsd_lower_A rmsd_upper_A'.split())
        for p in sorted(source.glob('*.npz')):
            z=np.load(p);groups=groups_for(z);n,L=z['coords'].shape[:2]
            base=dest/p.stem;rows=read(base.with_suffix('.pairs.csv'));tm=[r for r in rows if r['metric']=='TM' and r['possible_optimum']=='1']
            top=max(tm,key=lambda r:rational(r,'lower'));rm,=[r for r in rows if r['metric'].startswith('RMS') and r['possible_optimum']=='1']
            cand={(r['i'],r['j']) for r in tm}
            for rfile in base.parent.glob(base.name+'.rank*.csv'):
                for r in read(rfile):
                    if (r['winner_i'],r['winner_j'])!=(top['i'],top['j']) or Fraction(int(r['cutoff_num']),int(r['cutoff_den']))>rational(top,'lower'):raise ValueError('incompatible rank cutoff')
                    if r['excluded']=='1':cand.discard((r['i'],r['j']))
            i,j=int(top['i']),int(top['j']);source_xyz=z['decimals']
            x,y=[np.vectorize(Fraction,otypes=[object])(source_xyz[k]) for k in (i,j)]
            q=[int(top[k]) for k in ('qx','qy','qz','qw')]
            t=[Fraction(int(top[k]),FINE) for k in ('tx','ty','tz')]
            exact=exact_pose(x,y,q,t,Fraction(d_lower(L,True,10**12),10**12))
            if exact<rational(top,'lower'):raise ValueError('grid witness exceeds direct source replay')
            w.writerow([*p.stem.split('_'),n,L,len(groups),sum(len(g)*(len(g)-1)//2 for g in groups),
                        i,j,top['model_i'],top['model_j'],canonical_floor(exact),len(cand),
                        rm['i'],rm['j'],rm['model_i'],rm['model_j'],
                        isqrt((rational(rm,'lower')*10**16).numerator//(rational(rm,'lower')*10**16).denominator)/10**8,
                        (isqrt((rational(rm,'upper')*10**16).numerator//(rational(rm,'upper')*10**16).denominator)+1)/10**8])


def summarize(source,dest,interim=False,prediction_cliques=False):
    from benchmarks.protein_native_cliques import constrained_clique
    native={};roster=dest/'nearest_deposition.csv'
    if roster.exists():
        for r in read(roster):
            if Fraction(r['witnessed_TM_floor12'])>=Fraction(4,5):
                native.setdefault(r['target'],set()).add(int(r['prediction']))
    profiles=[]
    with output(dest/'counts.csv') as outfile, output(dest/'transfer.csv') as abl, output(dest/'nmr_cliques.csv') as clique_file, output(dest/'prediction_cliques.csv') as pc:
        summary=csv.writer(outfile,lineterminator='\n');compare=csv.writer(abl,lineterminator='\n')
        pw=csv.writer(pc,lineterminator='\n');pw.writerow('target cutoff roster lower_size possible_size representative_local_models'.split());cw=csv.writer(clique_file,lineterminator='\n');cw.writerow('pdb cutoff lower_size upper_size deposited_witness_models'.split())
        summary.writerow('system pool models sites pairs cutoff above_guaranteed below_guaranteed open'.split())
        compare.writerow('system pool cutoff method above_guaranteed below_guaranteed open'.split())
        for p in sorted(source.glob('*.npz')):
            z=np.load(p);base=dest/p.stem;nn,L=z['coords'].shape[:2]
            reps,idx,low,upper,cost,du,m=prepare(z,base)
            rows=bracket(base.with_suffix('.brackets.csv.gz'));congruent=nn*(nn-1)//2-sum(int(r['multiplicity']) for r in rows)
            yes=np.zeros_like(m);no=np.full_like(m,101)
            for r in rows:
                i,j=idx[int(r['i'])],idx[int(r['j'])]
                lo,hi=rational(r,'lower'),rational(r,'upper')
                yes[i,j]=max([0]+[t for t in CUTS if lo>=Fraction(t,100)])
                no[i,j]=min([101]+[t for t in CUTS if hi<Fraction(t,100)])
            observed=[];states=[]
            for path in sorted(base.parent.glob(base.name+'.cover*.csv.gz')):
                for r in read(path):
                    if r['excluded']=='1':
                        i,j=idx[int(r['i'])],idx[int(r['j'])]
                        t=int(r['cutoff']);no[i,j]=min(no[i,j],t);observed.append((i,j,t*10000))
            final=base.with_suffix('.final.csv')
            if final.exists():
                for r in read(final):
                    if int(r['excluded']):
                        i,j=idx[int(r['i'])],idx[int(r['j'])];t=int(r['cutoff']);no[i,j]=min(no[i,j],t);observed.append((i,j,t*10000))
            for path in sorted([*base.parent.glob(base.name+'.p*.csv.gz'),*base.parent.glob(base.name+'.m*.csv.gz')]):
                try:records=read(path)
                except EOFError:
                    if interim:continue
                    raise
                for r in records:
                    if r['excluded']=='1':
                        i,j=idx[int(r['i'])],idx[int(r['j'])]
                        observed.append((i,j,int(r['cutoff_ticks'])))
            for kind in ('direct','metric','score','both'):
                lo,hi=initial(low,upper,cost,du,kind)
                for i,j,c in observed:
                    hi=add_upper(hi,cost,du,i,j,c,kind)
                if np.any(lo>hi):raise ArithmeticError('a certified upper fell below a witness')
                for t in CUTS:
                    a=((lo>=t*10000)|(yes>=t));b=((hi<t*10000)|(no<=t))
                    if np.any(np.triu(a&b,1)):raise ValueError('contradictory threshold labels')
                    pos=int(np.triu(m*a,1).sum())+congruent;neg=int(np.triu(m*b,1).sum())
                    count=nn*(nn-1)//2;u=count-pos-neg
                    compare.writerow([*base.name.split('_'),t,kind,pos,neg,u])
                    if kind=='both':
                        summary.writerow([*base.name.split('_'),nn,L,count,t,pos,neg,u])
                        states.append(np.where(a,'A',np.where(b,'R','U')))
                        if len(states)==len(CUTS):
                            with output(base.with_suffix('.states.csv.gz')) as sf:
                                sw=csv.writer(sf,lineterminator='\n');sw.writerow(['i','j','states_70_75_80_85_90_95'])
                                sw.writerows((int(reps[i]),int(reps[j]),''.join(mat[i,j] for mat in states)) for i,j in zip(*np.triu_indices(len(reps),1)))
                        if base.name.endswith('_nmr') or prediction_cliques:
                            def clique(mask):
                                mask=np.triu(mask,1);mask=mask|mask.T
                                adj=[sum(1<<int(k) for k in np.flatnonzero(line)) for line in mask]
                                return maximum_clique(adj)
                            small=clique(a);large=clique(~b)
                            if base.name.endswith('_nmr'):
                                if congruent:raise ValueError('native clique witness expects distinct conformers')
                                cw.writerow([base.name.split('_')[0],t,len(small),len(large),' '.join(str(int(k)+1) for k in sorted(small))])
                            else:
                                target=base.name.split('_')[0]
                                if target in native:
                                    ids=list(map(int,reps));bounds=[]
                                    for mask,unrestricted in ((a,small),(~b,large)):
                                        mask=np.triu(mask,1);mask=mask|mask.T
                                        graph=[sum(1<<int(k) for k in np.flatnonzero(line)) for line in mask]
                                        bounds.append(len(constrained_clique(graph,ids,native[target],unrestricted)))
                                    profiles.append([target,t,len(set(ids)&native[target]),len(small),len(large),*bounds])
                                if t==80:
                                    with output(base.with_suffix('.graph80.csv.gz')) as g:
                                        per=csv.writer(g,lineterminator='\n');per.writerow(['i','j','state'])
                                        per.writerows((int(reps[i]),int(reps[j]),'A' if a[i,j] else 'R' if b[i,j] else 'U') for i,j in zip(*np.triu_indices(len(reps),1)))
                                pw.writerow([target,t,'distinct_geometries',len(small),len(large),' '.join(str(int(reps[k])) for k in sorted(small))])
                                classes=z['geometry_class']
                                def expand(mask):
                                    v=np.triu(mask,1);v=v|v.T;np.fill_diagonal(v,True)
                                    return v[classes[:,None],classes[None,:]]
                                small=clique(expand(a));large=clique(expand(~b))
                                pw.writerow([target,t,'all_files',len(small),len(large),' '.join(map(str,sorted(small)))])

    if profiles:
        with output(dest/'native_group_persistence.csv') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('target group_cutoff_percent geometries_with_demonstrated_NMR_match_80 group_lower group_upper constrained_lower constrained_upper'.split())
            w.writerows(profiles)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['rank','graph'])
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('--interim',action='store_true');p.add_argument('--prediction-cliques',action='store_true')
    a=p.parse_args()
    if a.action=='rank':rankings(a.source,a.dest)
    else:summarize(a.source,a.dest,a.interim,a.prediction_cliques)
