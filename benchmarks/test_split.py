"""Run the target-level comparison, from cached C3' coordinates."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from metrictm import two_point_penalty

OUT = Path('results/test42')
SEED = 20261206


def rna_scale(length):
    for cutoff, scale in [(11, .3), (15, .4), (19, .5), (23, .6), (29, .7)]:
        if length <= cutoff:
            return scale
    return .6 * np.sqrt(length-.5) - 2.5


def fit(x, y, weights):
    """Batched row-vector Kabsch. weights has shape (pairs, sites, 1)."""
    w = weights / weights.sum(axis=1, keepdims=True)
    a = x - (x*w).sum(axis=1, keepdims=True)
    cy = (y*w).sum(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd((a*w).transpose(0, 2, 1) @ (y-cy))
    u[:, :, -1] *= np.where(np.linalg.det(u @ vt) < 0, -1., 1.)[:, None]
    return a @ (u @ vt) + cy


def sites(x, y, d):
    return 1/(1+np.sum(((x-y)/d)**2, axis=2))


def refinement(x, y, d, initial):
    best = initial.mean(axis=1)
    active = np.arange(len(x))
    values = initial
    for _ in range(10):
        if not len(active):
            break
        z = fit(x[active], y[active], values[:, :, None]**2)
        values = sites(z, y[active], d)
        current = values.mean(axis=1)
        keep = current > best[active]+1e-10
        best[active] = np.maximum(current, best[active])
        active, values = active[keep], values[keep]
    return best


def index(coords, seed):
    n, length, _ = coords.shape
    rng = np.random.default_rng(seed)
    pivot = rng.integers(n)
    poses = fit(coords, coords[pivot:pivot+1], np.ones((1, length, 1)))
    edges = np.stack([rng.permutation(length)[:length//2*2].reshape(-1, 2) for _ in range(8)])
    lengths = np.linalg.norm(coords[:, edges[:,:,0]]-coords[:, edges[:,:,1]], axis=-1)
    return poses, lengths


def matching(lengths, i, j, d, length):
    loss = two_point_penalty(abs(lengths[i]-lengths[j])/d)
    return 1-loss.sum(axis=2).max(axis=1)/length


def triplets(coords, i, j, d, seed):
    """Eight partitions. For each triple bound the two largest site losses."""
    rng = np.random.default_rng(seed)
    length = coords.shape[1]
    best = np.ones(len(i))
    for _ in range(8):
        a,b,c = rng.permutation(length)[:length//3*3].reshape(-1,3).T
        lengths = np.stack([np.linalg.norm(coords[:,x]-coords[:,y],axis=-1)
                            for x,y in [(a,b),(b,c),(c,a)]], axis=-1)
        delta = abs(lengths[i]-lengths[j])/(2*d)
        high, mid = delta.max(axis=2)**2, delta.min(axis=2)**2
        best = np.minimum(best, 1-(high/(1+high)+mid/(1+mid)).sum(axis=1)/length)
    return best


def run(coords, d, tau, seed, strategy):
    """All paths implement identical accept/reject/unresolved semantics."""
    n, length, _ = coords.shape
    i,j = np.triu_indices(n,1)
    ans = np.zeros(len(i), dtype=np.int8)
    weights = np.ones((1,length,1))
    calls = 0

    def screen(ids):
        poses, lengths = index(coords,seed)
        cf = sites(poses[i[ids]],poses[j[ids]],d).mean(axis=1)
        ans[ids[cf>=tau]] = 1
        rest = ids[cf<tau]
        if len(rest):
            upper = matching(lengths,i[rest],j[rest],d,length)
            ans[rest[upper<tau]] = -1

    if strategy == 'screen_first':
        screen(np.arange(len(i)))
    ids = np.flatnonzero(ans==0)
    if len(ids):
        x,y = coords[i[ids]],coords[j[ids]]
        initial = sites(fit(x,y,weights),y,d)
        lower = initial.mean(axis=1)
        active = np.ones(len(ids), dtype=bool) if strategy == 'exhaustive' else lower<tau
        calls = int(active.sum())
        if calls:
            lower[active] = refinement(x[active],y[active],d,initial[active])
        ans[ids[lower>=tau]] = 1
    if strategy != 'screen_first' and np.any(ans==0):
        screen(np.flatnonzero(ans==0))
    return ans, calls


def experiment(cache):
    groups = defaultdict(list)
    with (OUT/'manifest.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status']=='ok':
                groups[row['target']].append(row)
    with gzip.open(OUT/'pairs.csv.gz','wt') as pairs, (OUT/'timings.csv').open('w') as times:
        pw,tw = csv.writer(pairs),csv.writer(times)
        pw.writerow('target i j within scale d common match triplet kabsch refined'.split())
        tw.writerow('target N L tau repeat strategy seconds irls_pairs accept reject unresolved'.split())
        for k,(target,rows) in enumerate(sorted(groups.items())):
            coords = np.stack([np.load(cache/(r['sha256']+'.npy')) for r in rows])
            n,length,_ = coords.shape
            i,j = np.triu_indices(n,1)
            seed = SEED + int(target,36)
            poses,lengths = index(coords,seed)
            x,y = coords[i],coords[j]
            direct = fit(x,y,np.ones((1,length,1)))
            for scale,d in [('fixed',3.5),('rna',rna_scale(length))]:
                common = sites(poses[i],poses[j],d).mean(axis=1)
                upper = matching(lengths,i,j,d,length)
                tri = triplets(coords,i,j,d,seed+1)
                init = sites(direct,y,d)
                ref = refinement(x,y,d,init)
                if np.any(np.maximum(ref,common)>np.minimum(upper,tri)+1e-12):
                    raise ValueError(f'inverted interval in {target}')
                for a,b,c,m,t,l,r in zip(i,j,common,upper,tri,init.mean(axis=1),ref):
                    pw.writerow([target,a,b,int(rows[a]['method']==rows[b]['method']),scale,d,c,m,t,l,r])
            for tau in [.5,.8,.9]:
                expected = np.where(np.maximum(common,ref)>=tau,1,np.where(upper<tau,-1,0))
                methods = ['exhaustive','fit_first','screen_first']
                for rep in range(3):
                    for shift in range(3):
                        method = methods[(k+rep+shift)%3]
                        start = perf_counter()
                        ans,calls = run(coords,d,tau,seed,method)
                        elapsed = perf_counter()-start
                        np.testing.assert_array_equal(ans,expected)
                        tw.writerow([target,n,length,tau,rep,method,elapsed,calls,
                                     sum(ans==1),sum(ans==-1),sum(ans==0)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    experiment(parser.parse_args().cache)
