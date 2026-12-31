"""Bounded-memory threshold joins. Run with one BLAS thread per worker."""
import argparse
import csv
import hashlib
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites


def block(start):
    end = min(start+512, int(offsets[-1]))
    positions = np.arange(start,end)
    i = np.searchsorted(offsets,positions,side='right')-1
    j = i+1+positions-offsets[i]
    decisions = np.zeros(len(i),dtype=np.int8)
    ids = np.arange(len(i))
    early_a = early_r = refined = fitted = 0

    def screen(ids):
        accepted = sites(poses[i[ids]],poses[j[ids]],scale).mean(axis=1)>=threshold
        decisions[ids[accepted]] = 1
        rest = ids[~accepted]
        if len(rest):
            upper = matching(features,i[rest],j[rest],scale,coords.shape[1])
            decisions[rest[upper<threshold]] = -1

    if policy=='screen_first':
        screen(ids)
        early_a,early_r = (np.count_nonzero(decisions==code) for code in (1,-1))
        ids = ids[decisions==0]
    fitted = len(ids)
    if fitted:
        x,y = coords[i[ids]],coords[j[ids]]
        initial = sites(fit(x,y,np.ones((1,coords.shape[1],1))),y,scale)
        score = initial.mean(axis=1)
        active = np.ones(fitted,dtype=bool) if policy=='exhaustive' else score<threshold
        refined = int(active.sum())
        if refined:
            score[active] = refinement(x[active],y[active],scale,initial[active])
        decisions[ids[score>=threshold]] = 1
    if policy!='screen_first' and np.any(decisions==0):
        screen(np.flatnonzero(decisions==0))
    counts = [early_a,early_r,fitted,refined,*[np.count_nonzero(decisions==c) for c in (1,-1,0)]]
    return counts,hashlib.sha256(decisions.tobytes()).digest()


def measure(x, d, tau, method, workers):
    global coords,scale,threshold,policy,poses,features,offsets
    start = perf_counter()
    coords,scale,threshold,policy = x,d,tau,method
    poses,features = index(x,SEED)
    offsets = np.r_[0,np.cumsum(np.arange(len(x)-1,0,-1))]
    prep = perf_counter()-start
    counts = np.zeros(7,dtype=np.int64)
    digest = hashlib.sha256()
    with mp.get_context('fork').Pool(workers) as pool:
        for values,part in pool.imap(block,range(0,int(offsets[-1]),512),chunksize=4):
            counts += values
            digest.update(part)
    return [perf_counter()-start,prep,*counts,digest.hexdigest()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--sizes',type=int,nargs='+',default=[100,300,1000])
    ap.add_argument('--tau',type=float,nargs='+',default=[.8])
    ap.add_argument('--policies',nargs='+',choices=['fit_first','screen_first','exhaustive'],
                    default=['fit_first','screen_first','exhaustive'])
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--repeats',type=int,default=1)
    ap.add_argument('--first-repeat',type=int,default=0)
    args = ap.parse_args()
    raw = np.load(args.cache)['coords']
    total,length,_ = raw.shape
    d = max(.5,1.24*np.cbrt(length-15)-1.8) if args.cache.stem=='T1284' else rna_scale(length)
    perm = np.random.default_rng(SEED).permutation(total)
    with args.out.open('x') as f:
        writer = csv.writer(f)
        writer.writerow('target N L scale tau repeat workers policy seconds prep_s early_accept early_reject fit_pairs irls_pairs accept reject unresolved decision_hash'.split())
        for n in args.sizes:
            if not 2<=n<=total:
                raise ValueError(n)
            x = raw[np.sort(perm[:n])]
            for tau in args.tau:
                expected = None
                for rep in range(args.first_repeat,args.first_repeat+args.repeats):
                    for k in range(len(args.policies)):
                        method = args.policies[(rep+k)%len(args.policies)]
                        result = measure(x,d,tau,method,args.workers)
                        if expected is not None and result[-1]!=expected:
                            raise ArithmeticError('Decision disagreement')
                        expected = result[-1]
                        writer.writerow([args.cache.stem,n,length,d,tau,rep,args.workers,method,*result])
                        f.flush()
                        print(args.cache.stem,n,tau,method,round(result[0],3),flush=True)


if __name__=='__main__':
    main()
