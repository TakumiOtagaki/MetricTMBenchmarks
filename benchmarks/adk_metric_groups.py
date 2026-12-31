"""Build a nested partition with pairwise guarantees from four pivot spokes."""
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from benchmarks.long_rna_cluster_cuts import ticks, UNIT


def build():
    with Path('results/long-rna-pools/adk-pivot-spokes.csv').open() as f:
        rows=list(csv.DictReader(f))
    pivots=sorted({int(r['pivot']) for r in rows})
    n=98
    height=np.full((len(pivots),n),UNIT,dtype=np.int64)
    known=np.zeros((len(pivots),n),bool)
    for r in rows:
        k=pivots.index(int(r['pivot']))
        j=int(r['frame'])
        height[k,j]=ticks(Fraction(int(r['score_lower_num']),int(r['score_lower_den'])),True)
        known[k,j]=True
    for k,p in enumerate(pivots):
        height[k,p]=0
        known[k,p]=True
    assert known.all()
    upper=np.minimum(UNIT,np.min(height[:,:,None]+height[:,None,:],axis=0))
    np.fill_diagonal(upper,0)
    tree=linkage(squareform(upper),method='complete')
    out=Path('results/long-rna-cluster-cuts')
    with (out/'adk-tree.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['left_node','right_node','distance_upper_ticks','frames'])
        w.writerows(tree.astype(int))
    with (out/'adk-groups.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['tau','group','frames','members','nonpivot_pairs'])
        for tau in (Fraction(8,10),Fraction(9,10),Fraction(95,100)):
            radius=ticks(tau,False)
            label=fcluster(tree,radius,criterion='distance')
            for group in np.unique(label):
                members=np.flatnonzero(label==group)
                assert upper[np.ix_(members,members)].max()<=radius
                other=sum(a not in pivots and b not in pivots for a,b in combinations(members,2))
                w.writerow([str(tau),group,len(members),' '.join(map(str,members)),other])


if __name__=='__main__':
    build()
