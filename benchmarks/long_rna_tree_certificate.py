"""Verify a one-group cut directly using one or four reference superpositions."""
import argparse
from time import process_time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster

from benchmarks.long_rna_tree_pools import OUT,write_csv
from benchmarks.adk_tree_compare import measured_vector
from benchmarks.pivot_distance_cascade import distance_ticks,upper_distance_squared,SCALE,UNIT
from benchmarks.test_split import rna_scale
from benchmarks.certificate_audit import scale_interval


def run(cache,target):
    with np.load(cache/f'{target}.npz') as z:
        grid,x=z['grid'],z['xyz']
    n,L,_=grid.shape
    a,b=np.triu_indices(n,1)
    rows=[]
    for count in (1,4):
        begin=process_time()
        centered=grid-grid[:,0:1]
        upper=np.full(len(a),SCALE,dtype=np.int64)
        for p in (np.arange(4)*n//4)[:count]:
            v=upper_distance_squared(centered,p,scale_interval(L)[0])
            h=np.array([distance_ticks(u,UNIT*L,True) for u in v])
            upper=np.minimum(upper,h[a]+h[b])
        num=SCALE**2-int(upper.max())**2
        cpu=process_time()-begin
        rows.append((target,f'pivots-{count}',count*(n-count)+count*(count-1)//2,num,SCALE**2,cpu))
    begin=process_time()
    d,_=measured_vector(x,a,b,[None,*np.linspace(0,L-L//2,4,dtype=int)],rna_scale(L))
    tree=linkage(d,method='complete')
    cpu=process_time()-begin
    saved=np.loadtxt(OUT/f'{target}-tree.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(tree,saved,rtol=0,atol=1e-10)
    for _,_,_,num,den,_ in rows:
        assert num>=0 and all(len(set(fcluster(tree,np.sqrt(1-p/100),criterion='distance')))==1
                              for p in (80,95,99) if num*100>=den*p)
    rows.append((target,'full-Kabsch-5',len(a),'','',cpu))
    write_csv(OUT/f'{target}-certificate.csv','target mode distinct_pairs min_score_lower_num min_score_lower_den cpu_s',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('target')
    run(**vars(p.parse_args()))
