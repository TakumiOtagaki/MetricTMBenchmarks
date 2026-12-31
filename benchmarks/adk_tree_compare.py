"""Compare AdK trees against certified threshold edges and interval merge tests."""
import argparse
import csv
import gzip
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

from benchmarks.md_adk_source import direct_trace
from benchmarks.long_rna_cluster_cuts import ticks, UNIT
from benchmarks.test_split import fit, sites


def measured_vector(x, i, j, starts, d):
    length = x.shape[1]
    scores=[]
    begin=process_time()
    for k in range(0,len(i),64):
        a,b=x[i[k:k+64]],x[j[k:k+64]]
        best=np.zeros(len(a))
        for start in starts:
            weight=np.ones((1,length,1))
            if start is not None:
                weight.fill(0)
                weight[:,start:start+length//2]=1
            for step in range(11):
                values=sites(fit(a,b,weight),b,d)
                best=np.maximum(best,values.mean(axis=1))
                weight=values[:,:,None]**2
        scores.extend(best)
    return np.sqrt(np.maximum(0,1-np.array(scores))),process_time()-begin


def measure(x,i,j,starts,d):
    vector,cpu=measured_vector(x,i,j,starts,d)
    return squareform(vector),cpu


def matrix(folder):
    n=98
    lo=np.zeros((n,n),dtype=int)
    hi=np.full((n,n),UNIT,dtype=int)
    np.fill_diagonal(hi,0)
    def read(name,lower):
        with gzip.open(folder/name,'rt') as f:
            for r in csv.DictReader(f):
                i,j=int(r['i']),int(r['j'])
                a,b=('lower_num','lower_den') if lower else ('upper_num','upper_den')
                v=ticks(Fraction(int(r[a]),int(r[b])),lower)
                if lower:
                    hi[i,j]=hi[j,i]=min(v,hi[i,j])
                else:
                    lo[i,j]=lo[j,i]=max(v,lo[i,j])
    read('adk_source_scores.csv.gz',True)
    read('adk_source_upper.csv.gz',False)
    with np.load(folder/'labels.npz') as z:
        truth={}
        for tau in (80,90,95):
            t=ticks(Fraction(tau,100),False)
            v=z[f'tau_{tau}']
            assert set(v)=={-1,1}
            adj=np.zeros((n,n),bool)
            adj[z['i'],z['j']]=adj[z['j'],z['i']]=v==1
            np.fill_diagonal(adj,True)
            truth[tau]=adj
            # Round genuine threshold statements outwards.
            hi[adj]=np.minimum(hi[adj],ticks(Fraction(tau,100),True))
            lo[~adj]=np.maximum(lo[~adj],t)
    assert np.all(lo<=hi)
    return lo,hi,truth


def pivot_matrix(pivots,upper):
    m=np.full_like(upper,UNIT)
    for p in pivots:
        m=np.minimum(m,upper[:,p,None]+upper[p,None,:])
    np.fill_diagonal(m,0)
    return m


def tree(mat,method):
    return linkage(squareform(mat),method=method)


def audit_merges(z,lower,upper):
    # Bounds on the next complete-linkage dissimilarity conditioned on
    # precisely the partition preceding each proposed merge.
    n=len(z)+1
    lo=np.zeros((2*n-1,2*n-1),dtype=int)
    hi=lo.copy()
    lo[:n,:n]=lower
    hi[:n,:n]=upper
    active=set(range(n)); records=[]
    for k,row in enumerate(z):
        a,b=map(int,row[:2])
        pairs=np.array([p for p in combinations(sorted(active),2) if set(p)!={a,b}],dtype=int)
        if len(pairs):
            i,j=pairs.T
            guaranteed=hi[a,b]<np.min(lo[i,j])
            impossible=lo[a,b]>np.min(hi[i,j])
        else:
            guaranteed,impossible=True,False
        records.append('forced' if guaranteed else 'impossible' if impossible else 'open')
        active.difference_update([a,b])
        node=n+k
        for j in active:
            lo[j,node]=lo[node,j]=max(lo[a,j],lo[b,j])
            hi[j,node]=hi[node,j]=max(hi[a,j],hi[b,j])
        active.add(node)
    return records


def main(data, ledger, out):
    out.mkdir(exist_ok=True,parents=True)
    x=direct_trace(data)[0]
    lo,hi,truth=matrix(ledger)
    n=len(x);i,j=np.triu_indices(n,1)
    with Path('results/long-rna-pools/adk-pivot-spokes.csv').open() as f:
        rows=list(csv.DictReader(f))
    pivots=sorted({int(r['pivot']) for r in rows})
    spokes=np.full_like(hi,UNIT)
    np.fill_diagonal(spokes,0)
    for r in rows:
        p,v=int(r['pivot']),int(r['frame'])
        spokes[p,v]=spokes[v,p]=min(spokes[p,v],ticks(Fraction(int(r['score_lower_num']),int(r['score_lower_den'])),True))
    arrays={}
    for method,starts in [('Kabsch-1',[None]),('Kabsch-5',[None,*np.linspace(0,107,4,dtype=int)])]:
        arrays[method]=measure(x,i,j,starts,1.24*np.cbrt(214-15)-1.8)
    arrays['four-pivots']=(pivot_matrix(pivots,spokes)/UNIT,0.)
    # To reproduce the published tree use its precise integer-tick heights,
    # including the tie order used by scipy.
    prior=np.loadtxt('results/long-rna-cluster-cuts/adk-tree.csv',delimiter=',',skiprows=1)
    with (out/'cuts.csv').open('w') as cf,(out/'merge-check.csv').open('w') as mf,(out/'pair-scores.csv.gz').open('wb') as raw:
        with gzip.open(raw,'wt') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['i','j','kabsch1','kabsch5','distance_lower_ticks','distance_upper_ticks','true80','true90','true95'])
            w.writerows(zip(i,j,1-arrays['Kabsch-1'][0][i,j]**2,1-arrays['Kabsch-5'][0][i,j]**2,lo[i,j],hi[i,j],*[truth[t][i,j].astype(int) for t in truth]))
        w=csv.writer(cf,lineterminator='\n');m=csv.writer(mf,lineterminator='\n')
        w.writerow('method linkage tau groups largest together true_within false_within similar_apart singlelink_membership_disagreements raw_pair_search_cpu_s'.split())
        m.writerow('method step cluster_a cluster_b status_given_previous_partition'.split())
        for name,(mat,cpu) in arrays.items():
            for kind in ('complete','single'):
                z=tree(mat,kind)
                if name=='four-pivots' and kind=='complete':
                    assert np.array_equal(z[:,:2],prior[:,:2]) and np.allclose(z[:,2],prior[:,2]/UNIT)
                if kind=='complete':
                    for k,status in enumerate(audit_merges(z,lo,hi)):
                        m.writerow([name,k+1,int(z[k,0]),int(z[k,1]),status])
                for tau,adj in truth.items():
                    lab=fcluster(z,np.sqrt(1-tau/100),criterion='distance')
                    same=lab[i]==lab[j]; good=adj[i,j]
                    _,ref=connected_components(adj,directed=False)
                    err=np.sum(same!=(ref[i]==ref[j])) if kind=='single' else ''
                    w.writerow([name,kind,tau,len(set(lab)),np.bincount(lab).max(),same.sum(),sum(same&good),sum(same&~good),sum(~same&good),err,cpu if name!='four-pivots' else ''])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','ledger','out'):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
