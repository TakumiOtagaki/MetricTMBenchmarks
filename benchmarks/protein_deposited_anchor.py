"""Can all deposited-match members of a consensus be displayed against the same NMR conformer?"""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np

from benchmarks.external_protein_graph import GRID,QUAT,fit_rt,quantize,placed,lower_num,d_lower,UNIT

def run(src,dest,target):
    with (dest/'reference_member_cliques.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['target']==target]
    row,=rows;ids=list(map(int,row['witness_member_clique_indices'].split()))
    z=np.load(src/(target+'_predictions.npz'));refs=np.load(src/(target+'_nmr.npz'))
    x=z['coords'][ids];y=refs['coords'];raw=z['coarse'][ids];native=refs['coarse']
    n,L=x.shape[:2];d=max(.5,1.24*np.cbrt(L-15)-1.8);dl=d_lower(L,True,GRID)
    with (dest/(target+'_deposited_anchors.csv')).open('w') as f,(dest/(target+'_deposited_anchor_poses.csv')).open('w') as p:
        w=csv.writer(f,lineterminator='\n');wp=csv.writer(p,lineterminator='\n')
        w.writerow('target deposited_model predictions weakest_prediction_pair_num weakest_prediction_to_deposited_num denominator verified_at_80 wall_seconds'.split())
        wp.writerow('deposited_model prediction qx qy qz qw tx_1e4 ty_1e4 tz_1e4'.split())
        for j,ref in enumerate(y):
            start=perf_counter();weights=np.ones((1,L,1))
            for _ in range(15):
                r,t,fit=fit_rt(x,ref[None],weights)
                weights=(1+np.sum((fit-ref)**2,axis=-1)/d**2)[:,:,None]**-2
            q,tr=quantize(r,t,GRID,QUAT);clouds=[placed(a,b,c) for a,b,c in zip(raw,q,tr)]
            pp=min(int(lower_num(a,b,dl)) for k,a in enumerate(clouds) for b in clouds[:k])
            pn=min(int(lower_num(a,native[j],dl)) for a in clouds)
            w.writerow([target,j+1,n,pp,pn,L*UNIT,int(5*min(pp,pn)>=4*L*UNIT),perf_counter()-start])
            wp.writerows([j+1,i,*a,*b] for i,a,b in zip(ids,q,tr))
def joint(src,dest,target):
    from benchmarks.protein_prediction_frames import fit
    with (dest/'reference_member_cliques.csv').open() as f:
        row,=[r for r in csv.DictReader(f) if r['target']==target]
    ids=list(map(int,row['witness_member_clique_indices'].split()))
    z=np.load(src/(target+'_predictions.npz'));refs=np.load(src/(target+'_nmr.npz'))
    x=np.concatenate((z['coords'][ids],refs['coords']))
    raw=np.concatenate((z['coarse'][ids],refs['coarse']))
    L=x.shape[1];d=max(.5,1.24*np.cbrt(L-15)-1.8);dl=d_lower(L,True,GRID)
    start=perf_counter();r,t,_,_=fit(x,d,.8);q,tr=quantize(r,t,GRID,QUAT)
    clouds=[placed(a,b,c) for a,b,c in zip(raw,q,tr)]
    weakest={}
    for k,cloud in enumerate(clouds):
        for j in range(k):
            kind=('P' if j<len(ids) else 'N')+('P' if k<len(ids) else 'N')
            value=int(lower_num(cloud,clouds[j],dl))
            weakest[kind]=min(weakest.get(kind,value),value)
    with (dest/(target+'_mixed_group.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('target predictions depositions weakest_PP_num weakest_PN_num weakest_NN_num denominator verified_at_80 wall_seconds'.split())
        w.writerow([target,len(ids),len(refs['coords']),weakest['PP'],weakest['PN'],weakest['NN'],L*UNIT,int(5*min(weakest.values())>=4*L*UNIT),perf_counter()-start])
    with (dest/(target+'_mixed_group_poses.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('pool local_prediction_or_deposited_model qx qy qz qw tx_1e4 ty_1e4 tz_1e4'.split())
        for k,(a,b) in enumerate(zip(q,tr)):
            w.writerow(['prediction' if k<len(ids) else 'deposited',ids[k] if k<len(ids) else k-len(ids)+1,*a,*b])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('dest',type=Path);p.add_argument('--target',default='2L5D')
    p.add_argument('--joint',action='store_true');a=p.parse_args()
    (joint if a.joint else run)(a.cache,a.dest,a.target)
