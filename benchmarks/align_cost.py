"""Time one initial assignment for a stratified sample of length-eligible RNA pairs."""
import csv
from pathlib import Path
import sys
from bisect import bisect_left,bisect_right
from time import process_time
import json
import numpy as np
from scipy.spatial.distance import cdist
from benchmarks import align_search as alg


def sample(lengths):
    rng=np.random.default_rng(20261222)
    chains=sorted((l,k) for k,l in lengths.items() if l)
    lens=[l for l,k in chains]
    for lo,hi in zip([1,41,101,201,501,1001,2001,3001],[40,100,200,500,1000,2000,3000,5000]):
        ids=range(bisect_left(lens,lo),bisect_right(lens,hi))
        for t in [6,7,8]:
            counts=np.cumsum([i-bisect_left(lens,(lens[i]*t+9)//10) for i in ids])
            for slot in rng.choice(counts[-1],size=5,replace=False):
                r=bisect_right(counts,slot)
                i=ids[r]
                j=i-(counts[r]-slot)
                assert j<i and lens[j]*10>=lens[i]*t
                yield lo,hi,t,int(counts[-1]),chains[j][1],chains[i][1]


def run(source,lib,out):
    alg.init(lib)
    with open('results/align-rna/lengths.csv') as f:
        sizes={r['chain']:int(r['observed']) for r in csv.DictReader(f)}
    jobs=list(sample(sizes))
    selected={k for row in jobs for k in row[-2:]}
    coords={}
    with source.open() as stream:
        for line in stream:
            if line.split('"',2)[1] in selected:
                k,xyz=json.loads(line)
                coords[k]=np.array(xyz,float)
    with out.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('min_maxL max_maxL tau stratum_pairs x y m n ordered_cpu free_cpu'.split())
        for z,(lo,hi,t,count,i,j) in enumerate(jobs):
            x,y=coords[i],coords[j]
            cx,u=alg.axes(x)
            cy,v=alg.axes(y)
            a=(x-cx)@u@v.T+cy
            times={}
            for order in (bool(z%2),not bool(z%2)):
                start=process_time()
                q=cdist(a,y,'sqeuclidean')
                q/=alg.D**2
                q+=1
                np.reciprocal(q,out=q)
                alg.match(q,order)
                times[order]=process_time()-start
                del q
            w.writerow([lo,hi,t/10,count,i,j,len(x),len(y),times[True],times[False]])
            f.flush()


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
