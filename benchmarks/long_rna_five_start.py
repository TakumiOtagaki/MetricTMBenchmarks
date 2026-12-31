"""Matched five-start threshold search on every pair or only after screening."""
import argparse
import csv
import gzip
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from benchmarks.fractional_quantized import UNIT, scale_upper
from benchmarks.test_split import SEED, fit, rna_scale, sites
from benchmarks.threshold_kabsch import block_features, compile_exclusion


def five_start(x,y,d):
    length=x.shape[1]
    hit=np.zeros(len(x),bool)
    starts=updates=0
    for start in [None,*np.linspace(0,length-length//2,4,dtype=int)]:
        active=np.flatnonzero(~hit)
        if not len(active):
            break
        starts+=len(active)
        weights=np.ones((1,length,1))
        if start is not None:
            weights.fill(0)
            weights[:,start:start+length//2]=1
        z=fit(x[active],y[active],weights)
        values=sites(z,y[active],d)
        for k in range(11):
            score=values.mean(axis=1)
            hit[active[score>=.8]]=True
            keep=score<.8
            if k:
                keep &= score>previous+1e-10
            if k==10 or not keep.any():
                break
            active=active[keep]
            previous=score[keep]
            updates+=len(active)
            z=fit(x[active],y[active],values[keep,:,None]**2)
            values=sites(z,y[active],d)
    return hit,starts,updates


def run(xyz, grid, screen, exclude):
    n,length,_=xyz.shape
    wall,cpu=perf_counter(),process_time()
    ii,jj=np.triu_indices(n,1)
    d=rna_scale(length)
    labels=np.zeros(len(ii),np.int8)
    if screen:
        pivot=np.random.default_rng(SEED).integers(n)
        posed=fit(xyz,xyz[pivot:pivot+1],np.ones((1,length,1)))
        lengths=block_features(grid,np.random.default_rng(SEED).permutation(length))
        dhi=scale_upper(length,False,10000)
    fits=starts=updates=shared=0
    for k in range(0,len(ii),64):
        ids=np.arange(k,min(k+64,len(ii)))
        if screen:
            near=sites(posed[ii[ids]],posed[jj[ids]],d).mean(axis=1)>=.8
            shared+=near.sum()
            labels[ids[near]]=1
            ids=ids[~near]
            far=exclude(lengths,ii[ids],jj[ids],dhi,UNIT*length//5)
            labels[ids[far]]=-1
            ids=ids[~far]
        if len(ids):
            hit,s,u=five_start(xyz[ii[ids]],xyz[jj[ids]],d)
            labels[ids[hit]]=1
            starts+=s
            updates+=u
            fits+=len(ids)
    return labels,(shared,fits,starts,updates,process_time()-cpu,perf_counter()-wall)


def main(cache,out,target):
    base=Path('results/long-rna-pools')
    with gzip.open(base/'certificates.csv.gz','rt') as f:
        truth={(int(r['i']),int(r['j'])) for r in csv.DictReader(f)
               if r['target']==target and r['kind']=='lower'}
    with np.load(cache/f'{target}.npz') as src:
        x,g=src['xyz'],src['grid']
    exclude=compile_exclusion()
    path=out/f'{target}.csv'
    done=set()
    if path.exists():
        with path.open() as prev:
            done={(int(r['rep']),int(r['screened'])) for r in csv.DictReader(prev)}
    with path.open('a' if done else 'w') as f:
        w=csv.writer(f,lineterminator='\n')
        if not done:
            w.writerow('target rep screened pairs positive negative open shared_accept fitted_pairs starts updates cpu_s wall_s'.split())
        for rep in range(2):
            for screen in ([False,True] if rep==0 else [True,False]):
                if (rep+1,int(screen)) in done:
                    continue
                labels,timing=run(x,g,screen,exclude)
                a,b=np.triu_indices(len(x),1)
                if set(zip(a[labels==1],b[labels==1]))!=truth:
                    raise ArithmeticError('positive IDs differ from certified labels')
                w.writerow([target,rep+1,int(screen),len(labels),sum(labels==1),sum(labels==-1),sum(labels==0),*timing]); f.flush()
                if screen and not rep:
                    np.savez_compressed(out/f'{target}-labels.npz',labels=labels)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path); p.add_argument('out',type=Path); p.add_argument('target')
    main(**vars(p.parse_args()))
