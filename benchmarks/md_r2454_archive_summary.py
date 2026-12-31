"""Component and maximum-group structure of a certified 9,045-model threshold graph."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from benchmarks.md_r2454_full_clique import solve
from benchmarks.md_r2454_hitting import enumerate_k
from benchmarks.md_r2454_results import maximal_cliques


def summarize(labels,lib,folder):
    with np.load(labels) as z:ids,state=z['id'],z['state']
    n=len(ids)
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    def pairs(h):
        i=np.searchsorted(starts,h,side='right')-1
        return i,i+1+h-starts[i]
    x,y=pairs(np.flatnonzero(state==1))
    i,j=pairs(np.flatnonzero(state>=0))
    lower,example=solve(n,x,y,lib,2000000)
    upper,_=solve(n,i,j,lib,2000000)
    possible=enumerate_k(n,i,j,lib,lower[0],100000)
    certified=enumerate_k(n,x,y,lib,lower[0],100000)
    if len(certified)==100000:raise ArithmeticError('Confirmed maximum-group enumeration truncated')
    if len(certified)!=len(set(map(tuple,certified))):raise ArithmeticError('Duplicate maximum group')
    uc=len(possible)>=100000
    csr=coo_matrix((np.ones(len(x),dtype=np.int8),(x,y)),shape=(n,n)).tocsr()
    components,assignment=connected_components(csr,directed=False)
    sizes=np.bincount(assignment,minlength=components)
    within=np.bincount(assignment[x],minlength=components)
    largest=int(sizes.argmax())
    if not np.array_equal(assignment[x],assignment[y]):raise ArithmeticError('Edge crosses components')
    cliques=maximal_cliques(x,y,state[np.flatnonzero(state==1)]==1)
    distribution=Counter(map(len,cliques));distribution[1]=int(np.sum(sizes==1))
    all_max={tuple(sorted(map(int,ids[v]))) for v in certified}
    other={tuple(sorted(map(int,ids[np.array(g)]))) for g in cliques if len(g)==lower[0]}
    if other!=all_max or not lower[0]==lower[1]:
        raise ArithmeticError('Independent maximum clique enumerations disagree')
    with (folder/'maximum_confirmed_groups.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['members'])
        for group in sorted(all_max):w.writerow([' '.join(map(str,group))])
    with (folder/'archive_components.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('component','size','certified_edges','members'))
        for c in np.argsort(-sizes,kind='stable'):
            w.writerow((c+1,sizes[c],within[c],' '.join(map(str,ids[assignment==c]))))
    with (folder/'archive_maximal_clique_sizes.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('size','maximal_groups'))
        w.writerows(sorted(distribution.items()))
    for name,xx,yy in [('archive_positive_pairs.csv.gz',x,y),('archive_open_pairs.csv.gz',*pairs(np.flatnonzero(state==0)))]:
        with gzip.open(folder/name,'wt') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(('archive_i','archive_j'));w.writerows(zip(ids[xx],ids[yy]))
    cases=np.bincount(state+1,minlength=3)
    meta=dict(models=n,pairs=len(state),negative=int(cases[0]),open=int(cases[1]),positive=int(cases[2]),
              positive_graph_maximum=lower[0],possible_graph_maximum_lower=upper[0],possible_graph_maximum_upper=upper[1],
              positive_maximum_group_count=len(certified),possible_groups_at_positive_maximum=len(possible),
              possible_group_list_truncated=uc,positive_graph_components=components,
              positive_graph_singletons=int((sizes==1).sum()),positive_graph_biggest_component=int(sizes[largest]),
              edges_in_biggest=int(within[largest]),all_pairs_in_biggest=int(sizes[largest]*(sizes[largest]-1)//2),
              core_known_maxima=sorted(set.intersection(*(set(g) for g in all_max))),
              state_sha256=hashlib.sha256(state.tobytes()).hexdigest())
    (folder/'archive_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('labels','library','folder'):p.add_argument(k,type=Path)
    a=p.parse_args();summarize(a.labels,a.library,a.folder)
