"""Independently enumerate maximal cliques after the targeted CASP16 edge checks."""
import argparse
import csv
import gzip
from collections import Counter
from itertools import combinations
from pathlib import Path


def maximal(graph):
    """Enumerate maximal cliques by Bron–Kerbosch with a graph-only pivot."""
    histogram=Counter()
    def visit(size,possible,excluded):
        if not possible and not excluded:
            histogram[size]+=1
            return
        pivot=max(possible|excluded,key=lambda v:len(possible&graph[v]))
        for v in sorted(possible-graph[pivot]):
            visit(size+1,possible&graph[v],excluded&graph[v])
            possible.remove(v)
            excluded.add(v)
    visit(0,set(graph),set())
    return max(histogram),sum(histogram.values())


def run(source,refinements,out):
    with gzip.open(source.with_suffix('.pairs.csv.gz'),'rt') as f:
        rows=list(csv.DictReader(f))
    with source.with_suffix('.models.csv').open() as f:
        models={(r['target'],r['model']):int(r['index']) for r in csv.DictReader(f) if r['status']=='included'}
    with out.open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow('target clique upper accepted_maximal_cliques possible_maximal_cliques recorded_clique_edges'.split())
        for path in refinements:
            with path.open() as f:
                summary=list(csv.DictReader(f))
            with path.with_suffix('.attempts.csv').open() as f:
                attempts=list(csv.DictReader(f))
            for record in summary:
                target=record['target']
                n=int(record['models'])
                state={(int(r['i']),int(r['j'])):r['label'] for r in rows if r['target']==target}
                for r in attempts:
                    if r['target']!=target:
                        continue
                    key=(int(r['i']),int(r['j']))
                    assert state[key]=='U'
                    state[key]=r['decision']
                assert Counter(state.values())=={k:int(record[v]) for k,v in
                        (('A','accepted'),('R','rejected'),('U','open'))}
                stats=[]
                for use in ({'A'},{'A','U'}):
                    graph={i:set() for i in range(n)}
                    for (i,j),label in state.items():
                        if label in use:
                            graph[i].add(j)
                            graph[j].add(i)
                    stats.append(maximal(graph))
                ids=sorted(models[target,name] for name in record['members'].split())
                assert len(ids)==len(set(ids))==stats[0][0]==int(record['clique'])
                assert stats[1][0]==int(record['possible_size'])
                edges=list(combinations(ids,2))
                assert all(state[e]=='A' for e in edges)
                writer.writerow([target,stats[0][0],stats[1][0],stats[0][1],stats[1][1],len(edges)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('refinements',type=Path,nargs='+')
    a=p.parse_args()
    run(a.source,a.refinements,a.out)
