"""Exact replay of the reference pair-score tree using lower bounds on distances."""
import csv
import gzip
import heapq
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from benchmarks.long_rna_cluster_cuts import UNIT


def lazy_tree(lower,output_distance,thresholds):
    n=len(lower)
    groups={i:[i] for i in range(n)}
    limit=np.zeros((2*n-1,2*n-1))
    # The margin covers floating comparisons in this replay. Input validation
    # checks every bound against the reference oracle before running the tree.
    limit[:n,:n]=np.maximum(0,lower-1e-10)
    ii,jj=np.triu_indices(n,1)
    heap=list(zip(limit[ii,jj],ii,jj))
    heapq.heapify(heap)
    fetched=np.eye(n,dtype=bool)
    records=[]
    z=[]
    todo=list(sorted(thresholds))
    opened=0
    while heap and len(groups)>1:
        key,a,b=heapq.heappop(heap)
        if a not in groups or b not in groups:
            continue
        # All heap keys lower-bound their cluster-pair distance. Thus no other
        # merge at or below this cutoff remains when the minimum exceeds it.
        while todo and key>todo[0]:
            records.append((todo.pop(0),opened,len(z)))
        idx=np.ix_(groups[a],groups[b])
        fresh=np.count_nonzero(~fetched[idx])
        opened+=fresh
        fetched[idx]=True
        fetched[np.ix_(groups[b],groups[a])]=True
        distance=float(output_distance[idx].max())
        if distance<key:
            raise ArithmeticError('violated lower bound')
        if distance>key:
            limit[a,b]=limit[b,a]=distance
            heapq.heappush(heap,(distance,a,b))
            continue
        merged=groups.pop(a)+groups.pop(b)
        node=n+len(z)
        z.append([a,b,distance,len(merged)])
        for c in groups:
            nxt=max(limit[a,c],limit[b,c])
            limit[node,c]=limit[c,node]=nxt
            heapq.heappush(heap,(nxt,c,node))
        groups[node]=merged
    records.extend((r,opened,len(z)) for r in todo)
    records.append((2.,opened,len(z)))
    assert opened==sum(fetched[ii,jj]) and len(z)==n-1
    return np.asarray(z),records


def same_clades(z):
    n=len(z)+1
    sets={i:frozenset([i]) for i in range(n)}
    for k,(a,b,_,_) in enumerate(z):
        sets[n+k]=sets[int(a)]|sets[int(b)]
    return {v for v in sets.values() if 1<len(v)<n}


def run():
    folder=Path('results/tree-controls')
    with gzip.open('results/long-rna-pools/certificates.csv.gz','rt') as f:
        positives={(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f) if r['kind']=='lower'}
    with (folder/'lazy.csv').open('w') as f,(folder/'structure.csv').open('w') as out:
        w=csv.writer(f,lineterminator='\n');v=csv.writer(out,lineterminator='\n')
        w.writerow('target bound score_cutoff pair_queries total_pairs merges reference_tree_matches'.split())
        v.writerow('target method linkage groups largest within_similar within_dissimilar similar_apart single_link_errors subtree_diff_vs_5start'.split())
        for p in sorted(folder.glob('7*.npz')):
            t=p.stem
            with np.load(p) as data:
                matrices={s:squareform(data[s]) for s in ('one','five','direct','reverse','upper')}
            n=len(matrices['one']);i,j=np.triu_indices(n,1)
            truth=np.array([(t,int(a),int(b)) in positives for a,b in zip(i,j)])
            from scipy.sparse.csgraph import connected_components
            _,ref=connected_components(squareform(truth),directed=False)
            for method,dist in [('Kabsch-1',matrices['one']),('Kabsch-5',matrices['five']),('four-pivots',matrices['upper']/UNIT)]:
                for kind in ['complete','single']:
                    z=linkage(squareform(dist),method=kind)
                    ref_tree=linkage(squareform(matrices['five']),method=kind)
                    lab=fcluster(z,np.sqrt(.2),criterion='distance')
                    within=lab[i]==lab[j]
                    v.writerow([t,method,kind,len(set(lab)),np.bincount(lab).max(),(within&truth).sum(),
                                (within&~truth).sum(),(~within&truth).sum(),
                                (within!=(ref[i]==ref[j])).sum() if kind=='single' else '',
                                len(same_clades(ref_tree)-same_clades(z))])
            ref_tree=linkage(squareform(matrices['five']),method='complete')
            taus=[.95,.9,.8,.7,.6]
            cutoffs=[np.sqrt(1-tau) for tau in taus]
            for tag,lb in [('metric-4',matrices['reverse']),('two-residue',matrices['direct']),
                           ('both',np.maximum(matrices['direct'],matrices['reverse']))]:
                assert np.all(lb/UNIT<=matrices['five']+1e-10)
                z,counts=lazy_tree(lb/UNIT,matrices['five'],cutoffs)
                matches=(np.array_equal(z[:,:2],ref_tree[:,:2]) and np.array_equal(z[:,2:],ref_tree[:,2:]))
                if not matches:
                    raise ArithmeticError('tree differs from fully evaluated reference')
                for (r,opened,merges),tau in zip(counts,taus+['whole_tree']):
                    w.writerow([t,tag,tau,opened,len(i),merges,int(matches)])
                f.flush()


if __name__=='__main__':
    run()
