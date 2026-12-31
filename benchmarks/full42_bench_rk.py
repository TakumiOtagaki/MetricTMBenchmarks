"""Matched threshold searches and a separate all-steps ablation on 42 RNA pools."""
import csv
from pathlib import Path
import sys
from time import process_time_ns
import numpy as np
from benchmarks.test_split import fit, sites, rna_scale, index, matching, SEED

TAU = .8
BLOCK = 512
PAIR = np.column_stack(np.triu_indices(152,1))


def search(xyz, d, seed, screen):
    n = xyz.shape[1]
    if screen:
        poses,lengths = index(xyz,seed)
    result = np.zeros(len(PAIR),dtype=np.int8)
    for k in range(0,len(PAIR),BLOCK):
        i,j = PAIR[k:k+BLOCK].T
        out = result[k:k+BLOCK]
        if screen:
            out[sites(poses[i],poses[j],d).mean(axis=1)>=TAU] = 1
            rest = np.flatnonzero(out==0)
            ub = matching(lengths,i[rest],j[rest],d,n)
            out[rest[ub<TAU-1e-10]] = -1
        ids = np.flatnonzero(out==0)
        if not len(ids):
            continue
        x,y = xyz[i[ids]],xyz[j[ids]]
        q = sites(fit(x,y,np.ones((1,n,1))),y,d)
        for step in range(11):
            hit = q.mean(axis=1)>=TAU
            out[ids[hit]] = step+2
            if step==10 or hit.all():
                break
            if hit.any():
                ids,x,y,q = ids[~hit],x[~hit],y[~hit],q[~hit]
            q = sites(fit(x,y,q[:,:,None]**2),y,d)
    return result


def ablation(xyz,d):
    scores = np.empty((len(PAIR),11))
    for k in range(0,len(PAIR),BLOCK):
        i,j = PAIR[k:k+BLOCK].T
        x,y = xyz[i],xyz[j]
        w = np.ones((1,xyz.shape[1],1))
        for step in range(11):
            q = sites(fit(x,y,w),y,d)
            scores[k:k+BLOCK,step] = q.mean(axis=1)
            w = q[:,:,None]**2
    assert np.all(np.diff(scores,axis=1)>=-1e-10)
    return scores


def run(cache,work,job,count):
    with open('results/review-1221/updates.csv') as f:
        targets = list(csv.DictReader(f))
    for idx,r in enumerate(targets):
        if idx%count != job:
            continue
        t = r['target']
        xyz = np.load(cache/(t+'.npy'))
        d = rna_scale(xyz.shape[1])
        seed = SEED+int(t,36)
        if idx==job:
            sites(fit(xyz,xyz,np.ones((1,xyz.shape[1],1))),xyz,d)
        out = {}
        for screen in [bool(idx%2),not bool(idx%2)]:
            begin = process_time_ns()
            result = search(xyz,d,seed,screen)
            elapsed = (process_time_ns()-begin)*1e-9
            name = 'screen' if screen else 'direct'
            out[name] = result
            out[name+'_s'] = elapsed
        scores = ablation(xyz,d)
        np.testing.assert_array_equal(out['direct']>0,scores[:,-1]>=TAU)
        np.testing.assert_array_equal(out['screen']>0,out['direct']>0)
        for step in [0,1,2,5,10]:
            assert sum(scores[:,step]>=TAU)==int(r['k'+str(step)])
        assert sum(out['screen']==1)==int(r['shared'])
        assert sum(out['screen']==-1)==int(r['excluded'])
        np.savez(work/(t+'.rk.npz'),scores=scores,**out)
        print(t,out['direct_s'],out['screen_s'],flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),*map(int,sys.argv[3:]))
