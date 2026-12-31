"""Frozen 0.8 rescue rules on CASP17 RNA R2454 and CASP16 protein T1284."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist

from benchmarks.fractional_pilot import DEST, METHODS
from benchmarks.fractional_matching import EdgeSet, full_edges, sparse_edges, upper_bound, penalties_for
from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites

EXPECTED = {'R2454':(96,343583,155821),'T1284':(113862,2928,382710)}
PAIR_SEED = 441279


def original(x,d):
    n,L,_ = x.shape
    poses,features = index(x,SEED)
    i,j = np.triu_indices(n,1)
    lower = np.zeros(len(i))
    upper = np.ones(len(i))
    states = np.zeros(len(i),dtype=np.int8)
    for k in range(0,len(i),512):
        part = np.arange(k,min(k+512,len(i)))
        lower[part] = sites(poses[i[part]],poses[j[part]],d).mean(axis=1)
        upper[part] = matching(features,i[part],j[part],d,L)
        if np.any(lower[part]>upper[part]+1e-12):
            raise ValueError('inverted original interval')
        active = part[(lower[part]<.8) & (upper[part]>=.8)]
        if len(active):
            a,b = x[i[active]],x[j[active]]
            init = sites(fit(a,b,np.ones((1,L,1))),b,d)
            val = init.mean(axis=1)
            remain = val<.8
            if remain.any():
                val[remain] = refinement(a[remain],b[remain],d,init[remain])
            lower[active] = np.maximum(lower[active],val)
        states[part] = np.where(lower[part]>=.8,1,np.where(upper[part]<.8,-1,0))
    return i,j,lower,upper,states


def run(cache,dest):
    tag = cache.stem
    start = perf_counter()
    with np.load(cache) as z:
        raw = z['coords']
        roster = np.sort(np.random.default_rng(SEED).permutation(len(raw))[:1000])
        x = raw[roster]
        labels = z['model_id' if tag=='R2454' else 'names'][roster]
    L = x.shape[1]
    d = rna_scale(L) if tag=='R2454' else max(.5,1.24*np.cbrt(L-15)-1.8)
    i,j,lower,old,state = original(x,d)
    seconds = perf_counter()-start
    counts = tuple(np.count_nonzero(state==s) for s in (1,-1,0))
    if counts != EXPECTED[tag]:
        raise ValueError(f'baseline counts {counts}')
    rng = np.random.default_rng(PAIR_SEED)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(state==s),min(bound,np.sum(state==s)),replace=False)
                                       for s,bound in [(0,2048),(1,512)]]))
    with (dest/(tag+'_roster.csv')).open('w') as f:
        wr = csv.writer(f)
        wr.writerow(['local_index','cache_index','archive_identifier'])
        wr.writerows(zip(range(len(x)),roster,labels))
    with (dest/(tag+'_timing.csv')).open('w') as tf, gzip.open(dest/(tag+'_witnesses.csv.gz'),'wt') as wf:
        tim = csv.writer(tf)
        tim.writerow(['method','pairs','index_s','evaluate_s'])
        tim.writerow(['baseline_from_npz',len(i),0,seconds])
        witness = csv.writer(wf)
        witness.writerow(['i','j','method','upper','residue_i-residue_j-numerator'])
        values = {}
        for rule in METHODS:
            tick=perf_counter()
            edges = sparse_edges(L,len(x),SEED) if rule.startswith('sparse') else full_edges(L)
            graph = EdgeSet(L,edges)
            features = np.stack([graph.features(a) for a in x]) if rule.startswith('sparse') else np.stack([pdist(a) for a in x])
            prep = perf_counter()-tick
            bounds=[]
            eval_s = 0.
            for p in selected:
                tick = perf_counter()
                a,b=i[p],j[p]
                weights = penalties_for(features[a],features[b],d)
                cert = graph.greedy(weights) if rule.endswith('_greedy') else graph.fractional(weights)
                u = upper_bound(L,cert,weights)
                eval_s += perf_counter()-tick
                if lower[p]>u+1e-12:
                    raise ValueError(f'inverted {tag} {a} {b} {rule}')
                bounds.append(u)
                if u<.8:
                    terms=' '.join(f'{ii}-{jj}-{c}' for (ii,jj),c in zip(edges[cert.ids],cert.twice))
                    witness.writerow([a,b,rule,u,terms])
            tim.writerow([rule,len(selected),prep,eval_s])
            values[rule]=bounds
    with gzip.open(dest/(tag+'_bounds.csv.gz'),'wt') as f:
        wr = csv.writer(f)
        wr.writerow(['i','j','original_state','lower','original_upper']+METHODS)
        wr.writerows(zip(i[selected],j[selected],state[selected],lower[selected],old[selected],*[values[k] for k in METHODS]))
    print(tag,counts,{r:np.count_nonzero(np.array(values[r])<.8) for r in METHODS},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    for source in args.inputs:
        run(source,args.output)
