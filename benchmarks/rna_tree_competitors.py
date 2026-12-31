"""Probe positive competitors at the actual heights needed by the RNA cut."""
import argparse
import csv
import gzip
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from benchmarks.certificate_audit import scale_interval
from benchmarks.long_rna_closure_stationary import kernel
from benchmarks.long_rna_cluster_cuts import UNIT,ticks
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import fit,sites,rna_scale


def main(cache,library,out,target,limit,resume):
    with np.load(cache/f'{target}.npz') as data, np.load(out/f'{target}.npz') as z:
        grid,xyz=data['grid'],data['xyz']
        five=squareform(z['five'])
    n,L,_=xyz.shape
    upper=np.full((n,n),UNIT,dtype=int)
    lower=np.zeros_like(upper)
    adj=np.eye(n,dtype=bool)
    for name,num,den in [('certificates','numerator','denominator'),('kabsch-lower-bounds','lower_num','lower_den')]:
        with gzip.open(f'results/long-rna-pools/{name}.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                if r['target']!=target or r.get('kind','lower')!='lower':
                    continue
                i,j=int(r['i']),int(r['j'])
                h=ticks(Fraction(int(r[num]),int(r[den])),True)
                if name=='certificates':
                    adj[i,j]=adj[j,i]=True
                upper[i,j]=upper[j,i]=min(upper[i,j],h)
    with (out/'edge-refinement.csv').open() as f:
        for r in csv.DictReader(f):
            if r['target']==target:
                i,j=int(r['i']),int(r['j'])
                lower[i,j]=lower[j,i]=int(r['distance_lower_ticks'])
    nc,lab=connected_components(adj,directed=False)
    dlo,dhi=scale_interval(L)
    fn=kernel(library)
    cached={}
    path=out/f'{target}-competitors.csv'
    prior=[]
    if resume and path.exists():
        with path.open() as f:
            prior=list(csv.DictReader(f))
    count=0
    with path.open('a' if prior else 'w') as f:
        w=csv.writer(f,lineterminator='\n')
        if not prior:
            w.writerow('target i j threshold_num threshold_den excluded distance_lower_ticks'.split())
        for c in range(nc):
            idx=np.flatnonzero(lab==c)
            if adj[np.ix_(idx,idx)].all():
                continue
            z=linkage(squareform(five[np.ix_(idx,idx)]),method='complete')
            groups={k:[v] for k,v in enumerate(idx)}
            for step,(a,b,h,_) in enumerate(z):
                if h>np.sqrt(.2):
                    break
                a,b=int(a),int(b)
                height=upper[np.ix_(groups[a],groups[b])].max()
                trial=(UNIT**2-(int(height)+2)**2)*100000//UNIT**2
                q=Fraction(trial,100000)
                for (u,A),(v,B) in combinations(groups.items(),2):
                    if {u,v}=={a,b} or not adj[np.ix_(A,B)].all() or lower[np.ix_(A,B)].max()>height:
                        continue
                    for i,j in sorted(((min(i,j),max(i,j)) for i in A for j in B),key=lambda e:-lower[e]):
                        # Skip thresholds already attained by a certified pose.
                        if upper[i,j]<=height:
                            continue
                        if count>=limit:
                            return
                        if count<len(prior):
                            row=prior[count]
                            assert (i,j,q)==(int(row['i']),int(row['j']),Fraction(int(row['threshold_num']),int(row['threshold_den'])))
                            count+=1
                            lower[i,j]=lower[j,i]=max(lower[i,j],int(row['distance_lower_ticks']))
                            if lower[i,j]>height:
                                break
                            continue
                        count+=1
                        if (i,j) not in cached:
                            weights=np.ones((1,L,1))
                            for _ in range(15):
                                pos=fit(xyz[i:i+1],xyz[j:j+1],weights)
                                weights=sites(pos,xyz[j:j+1],rna_scale(L))[:,:,None]**2
                            iw=np.rint(1024*weights.ravel()).astype(np.int64)
                            cached[i,j]=(iw,weighted_floor(grid[i],grid[j],iw))
                        weights,floor=cached[i,j]
                        stats=np.zeros(4,np.int64)
                        ok=fn(grid[i],grid[j],np.zeros_like(grid[i]),L,dlo,dhi,20000,16,stats,q.numerator,q.denominator,weights,floor)
                        if ok not in (0,1) or stats[2]:
                            raise ArithmeticError('invalid cover')
                        low=ticks(q,False) if ok else 0
                        w.writerow([target,i,j,q.numerator,q.denominator,ok,low]);f.flush()
                        if ok:
                            lower[i,j]=lower[j,i]=max(low,lower[i,j])
                        if lower[i,j]>height:
                            break
                groups[len(idx)+step]=groups.pop(a)+groups.pop(b)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('cache','library','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('target')
    p.add_argument('--limit',type=int,default=80)
    p.add_argument('--resume',action='store_true')
    main(**vars(p.parse_args()))
