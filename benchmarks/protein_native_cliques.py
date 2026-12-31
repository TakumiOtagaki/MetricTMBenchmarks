"""Largest consensus group conditional on containing a structure that matches a deposition."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from benchmarks.consensus_bounds import maximum_clique

def constrained_clique(adj, nodes, sources, unrestricted):
    """Largest clique containing at least one member of sources."""
    best=()
    node_set=set(nodes)
    for t in sorted(node_set.intersection(sources)):
        i=nodes.index(t)
        if i in unrestricted:
            return tuple(nodes[j] for j in unrestricted)
        hood=[j for j in range(len(nodes)) if adj[i]&(1<<j)]
        if len(hood)+1<=len(best):
            continue
        # For a clique containing i, every other entry must be its neighbor.
        subset=[sum(1<<k for k,h in enumerate(hood) if adj[j]&(1<<h)) for j in hood]
        proposal=(t,)+tuple(nodes[hood[j]] for j in maximum_clique(subset))
        if len(proposal)>len(best):
            best=proposal
    return best


def run(dest):
    with (dest/'nearest_deposition.csv').open() as f:bounds=list(csv.DictReader(f))
    with (dest/'reference_member_cliques.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target distinct_traces_with_witness max_size_requiring_witness_lower max_size_requiring_witness_upper unrestricted_lower unrestricted_upper witness_member_clique_indices'.split())
        for path in sorted(dest.glob('*_predictions.graph80.csv.gz')):
            tag=path.name.split('_')[0]
            with gzip.open(path,'rt') as g:edges=list(csv.DictReader(g))
            nodes=sorted({int(r['i']) for r in edges}|{int(r['j']) for r in edges})
            lookup={v:k for k,v in enumerate(nodes)}
            sources={int(r['prediction']) for r in bounds if r['target']==tag and Fraction(r['witnessed_TM_floor12'])>=Fraction(4,5)}
            restrict=sorted(set(nodes)&sources)
            take={};whole={}
            for method in ('lower','upper'):
                adj=[0]*len(nodes)
                for r in edges:
                    if r['state']=='R' or (method=='lower' and r['state']!='A'):continue
                    i,j=lookup[int(r['i'])],lookup[int(r['j'])]
                    adj[i]|=1<<j;adj[j]|=1<<i
                all_clique=maximum_clique(adj);whole[method]=len(all_clique)
                take[method]=constrained_clique(adj,nodes,sources,all_clique)
            w.writerow([tag,len(restrict),len(take['lower']),len(take['upper']),whole['lower'],whole['upper'],' '.join(map(str,sorted(take['lower'])))])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);run(p.parse_args().dest)
