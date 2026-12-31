"""Compare prediction-only clique membership with distance to the nearest deposited C-alpha trace."""
import argparse
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.closest_full_protein import rmsd_pose
from benchmarks.fractional_positive_audit import FINE,d_lower,fit_rt,fine_witness
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.closest_protein_replay import canonical_floor

PREC=10**8

def enclose_root(e,L,upper):
    den=L*FINE**2;sq=e*PREC**2
    val=isqrt(sq//den)
    if upper and val*val*den<sq:val+=1
    return val

def median(seq):
    if not seq:return ''
    v=sorted(seq);return (v[len(v)//2]+v[(len(v)-1)//2])/(2*PREC)

def measure(src,dest):
    with (dest/'nearest_deposition.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target prediction nearest_deposited_candidate nearest_possible_count rmsd_lo_ticks1e8 rmsd_hi_ticks1e8 witnessed_TM_deposited witnessed_TM_floor12 TM_qx TM_qy TM_qz TM_qw tx_1e6 ty_1e6 tz_1e6 seconds'.split())
        for source in sorted(src.glob('*_predictions.npz')):
            tag=source.stem.split('_')[0];p=np.load(source);z=np.load(src/(tag+'_nmr.npz'))
            x=p['coords'];y=z['coords'];gx=p['fine'];gy=z['fine'];n,L=x.shape[:2];ids=p['geometry_class']
            w0=np.ones(L,np.int64);d=1.24*np.cbrt(L-15)-1.8;dlo=d_lower(L,True,FINE);memo={}
            for k in range(n):
                start=perf_counter();c=int(ids[k])
                if c not in memo:
                    r,t,v=fit_rt(x[k:k+1],y,np.ones((1,L,1)))
                    # A proposed nearest j supplies a rigorous upper bound.
                    j=int(np.argmin(np.sum((v-y)**2,axis=(1,2))))
                    up,_=rmsd_pose(x[k],y[j],gx[k],gy[j])
                    floors=[weighted_floor(gx[k],g,w0) for g in gy]
                    contenders=[h for h,a in enumerate(floors) if a<=up]
                    if j not in contenders:raise ArithmeticError('source bounds disagree')
                    # Check any other indistinguishable RMSD survivors.
                    for h in contenders:
                        if h==j:continue
                        u,_=rmsd_pose(x[k],y[h],gx[k],gy[h])
                        if u<up:up,j=u,h
                    if min(floors)>up:raise ArithmeticError('invalid nearest distance')
                    possible=sum(a<=up for a in floors)
                    for _ in range(12):
                        s=1/(1+np.sum((v-y)**2,axis=-1)/d**2)
                        r,t,v=fit_rt(x[k:k+1],y,(s*s)[:,:,None])
                    best=int(np.argmax(np.mean(1/(1+np.sum((v-y)**2,axis=-1)/d**2),axis=1)))
                    num,den,quat,shift=fine_witness(gx[k],gy[best],r[best],t[best],dlo)
                    memo[c]=[j+1,possible,enclose_root(min(floors),L,False),enclose_root(up,L,True),best+1,
                             canonical_floor(Fraction(num,den)),*quat,*shift]
                w.writerow([tag,k,*memo[c],perf_counter()-start]);f.flush()


def summarize(dest):
    def read(n):
        with (dest/n).open() as f:return list(csv.DictReader(f))
    members={r['target']:set(map(int,r['representative_local_models'].split())) for r in read('prediction_cliques.csv') if r['cutoff']=='80' and r['roster']=='distinct_geometries'}
    features={(r['target'],int(r['local_index'])):r for r in read('roster.csv') if r['pool']=='predictions'}
    records=read('nearest_deposition.csv')
    with (dest/'nearest_deposition_groups.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target method membership distinct_geometries median_nearest_RMSD_lower_A median_nearest_RMSD_upper_A demonstrated_TM_at_least_0_8'.split())
        for tag,subset in sorted(members.items()):
            seen=set();eligible=[]
            for r in records:
                if r['target']!=tag:continue
                k=int(r['prediction']);meta=features[tag,k];c=int(meta['geometry_class'])
                if c in seen:continue
                seen.add(c);eligible.append((k in subset,meta['method'],r))
            if len(eligible)!=152 or sum(m for m,_,_ in eligible)!=len(subset):raise ValueError('clique source roster mismatch')
            for method in ['all',*sorted({m for _,m,_ in eligible})]:
                for status in (True,False):
                    rs=[r for m,u,r in eligible if m==status and (method=='all' or method==u)]
                    w.writerow([tag,method,'inside' if status else 'outside',len(rs),
                                median([int(r['rmsd_lo_ticks1e8']) for r in rs]),
                                median([int(r['rmsd_hi_ticks1e8']) for r in rs]),
                                sum(Fraction(r['witnessed_TM_floor12'])>=Fraction(4,5) for r in rs)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--summary-only',action='store_true');a=p.parse_args()
    if not a.summary_only:measure(a.source,a.dest)
    summarize(a.dest)
