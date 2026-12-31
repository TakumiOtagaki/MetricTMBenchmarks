"""Replay only uncertain edges crossing certified single-linkage components."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components


def main():
    base=Path('results/long-rna-closure')
    folder=Path('results/long-rna-cluster-cuts')
    def read(p):
        with p.open() as f:
            return list(csv.DictReader(f))
    def key(r):
        return r['target'],int(r['i']),int(r['j'])
    stationary={key(r):r for r in read(base/'stationary-covers.csv')}
    rotation={key(r):r for r in read(base/'rotation-matching.csv')}
    pos=defaultdict(list)
    with gzip.open('results/long-rna-pools/certificates.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['kind']=='lower':
                t,i,j=key(r)
                pos[t].append((i,j))
    with (folder/'single-linkage-replay.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target components initial_open skip_internal checked_crossing all_tail_cpu_s crossing_tail_cpu_s'.split())
        for t,edges in sorted(pos.items()):
            adj=np.eye(152,dtype=bool)
            for i,j in edges:
                adj[i,j]=adj[j,i]=True
            n,labels=connected_components(adj,directed=False)
            skip=check=0
            all_time=cross_time=0.
            for k,r in rotation.items():
                if k[0]!=t:
                    continue
                time=float(r['cpu_s'])
                if not int(r['excluded']):
                    assert stationary[k]['verdict']=='reject'
                    time+=float(stationary[k]['cpu_s'])
                all_time+=time
                if labels[k[1]]==labels[k[2]]:
                    skip+=1
                else:
                    check+=1; cross_time+=time
            w.writerow([t,n,check+skip,skip,check,all_time,cross_time])


if __name__=='__main__':
    main()
