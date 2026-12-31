"""Find minimum representative and mutually compatible covers of the certified R2454 sample."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from benchmarks.md_adk_cover_groups import mask,ids,minimum_cover,separated_sets
from benchmarks.md_r2454_results import maximal_cliques,MANIFEST


def run(folder):
    with MANIFEST.open() as f:
        roster=[int(r['archive_identifier']) for r in csv.DictReader(f)]
    with np.load(folder/'certified_labels.npz') as z:states=z['R2454']
    n=len(roster)
    x,y=np.triu_indices(n,1)
    if len(states)!=len(x) or (states==0).any():raise ValueError('Require a complete threshold graph')
    adj=np.eye(n,dtype=bool)
    adj[x,y]=adj[y,x]=states==1
    total,components=connected_components(adj,directed=False)
    summary=[];sets=[]
    for c in range(total):
        global_ids=np.flatnonzero(components==c)
        if len(global_ids)==1:
            summary.append((c+1,1,0,1,1,str(roster[global_ids[0]]),str(roster[global_ids[0]])))
            continue
        a=adj[np.ix_(global_ids,global_ids)]
        size=len(a)
        def names(local):
            return ' '.join(str(roster[global_ids[k]]) for k in local)
        hood=[mask(np.flatnonzero(row)) for row in a]
        reps=minimum_cover(hood,size)
        disjoint=[mask(j for j in range(size) if hood[i]&hood[j]==0) for i in range(size)]
        lower_rep=separated_sets(disjoint,size,len(reps)) or ()
        vx,vy=np.triu_indices(size,1)
        cliques=maximal_cliques(vx,vy,a[vx,vy])
        assert all(cliques)
        max_bits=[mask(g) for g in cliques]
        chosen=minimum_cover(max_bits,size)
        incompatible=[mask(np.flatnonzero(~r)) for r in a]
        lower_clique=separated_sets(incompatible,size,len(chosen)) or ()
        summary.append((c+1,size,int(a[vx,vy].sum()),len(reps),len(chosen),names(lower_rep),names(lower_clique)))
        for v in reps:sets.append((c+1,'representative',roster[global_ids[v]],names(ids(hood[v]))))
        unseen=(1<<size)-1
        for q in chosen:
            members=tuple(ids(max_bits[q]&unseen));unseen&=~max_bits[q]
            if not members or not a[np.ix_(members,members)].all():raise ArithmeticError('Invalid clique')
            sets.append((c+1,'pairwise','',names(members)))
        if unseen or not all(any(a[i,r] for r in reps) for i in range(size)):
            raise ArithmeticError('Incomplete cover')
    for name,columns,rows in (
        ('component_covers.csv','component vertices edges minimum_representatives minimum_pairwise_groups disjoint_neighborhood_witnesses incompatible_witnesses',summary),
        ('component_group_members.csv','component type representative members',sets)):
        with (folder/name).open('w') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(columns.split());w.writerows(rows)
    print('components, minimum representatives, minimum pairwise groups:',total,sum(r[3] for r in summary),sum(r[4] for r in summary))
    print('largest component:',max(summary,key=lambda r:r[1]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
