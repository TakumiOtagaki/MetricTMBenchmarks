"""Evaluate completed batches under previously measured US-align CPU budgets."""
import csv
import gzip
import sys
from pathlib import Path
from time import process_time_ns
import numpy as np
from measure import fit, sites, rna_scale, targets

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def pools(short,long):
    for r in read('targets.csv'):
        t = r['target']
        xyz = np.load(Path(short)/(t+'.npy'))
        i,j = np.triu_indices(len(xyz),1)
        yield t,xyz[i],xyz[j],i,j,float(r['US_cpu_s'])
    for t in targets:
        xyz = np.load(Path(long)/(t+'.npz'))['xyz'].astype(float)
        i,j = np.array([(int(r['i']),int(r['j'])) for r in read('long.csv') if r['target']==t]).T
        times = [float(r['batch_cpu_ms']) for r in read(t+'.csv')
                 if int(r['L'])==xyz.shape[1] and r['method']=='US']
        assert len(times)==30
        yield t,xyz[i],xyz[j],i,j,np.median(times)/1000

def fragments(n):
    yield 0,n
    for length,count in [(n//2,4),(max(4,n//4),8),(4,16),(max(4,n//8),16)]:
        for start in np.linspace(0,n-length,count,dtype=int):
            yield start,length
    rng = np.random.default_rng(1222+n)
    while True:
        length = int(np.exp(rng.uniform(np.log(4),np.log(n))))
        yield rng.integers(n-length+1),length

def search(x,y,budget,mode):
    begin = process_time_ns()
    n = x.shape[1]
    d = rna_scale(n)
    best = np.zeros(len(x))
    bq = np.zeros(x.shape[:2])
    used = 0
    starts = steps = 0
    seen = set()
    for start,length in fragments(n):
        if (start,length) in seen:
            continue
        seen.add((start,length))
        w = np.zeros((1,n,1))
        w[:,start:start+length] = 1
        q = sites(fit(x,y,w),y,d)
        prev = q.mean(axis=1)
        if mode=='hybrid' and starts>0 and starts%5==0:
            q = np.where((prev>best)[:,None],q,bq)
            prev = q.mean(axis=1)
        for k in range(1,501 if mode=='depth' else 11):
            q = sites(fit(x,y,q[:,:,None]**2),y,d)
            s = q.mean(axis=1)
            if mode=='depth' or k==10 or len(seen)==1:
                good = s>best
                new = np.maximum(best,s)
                if mode=='hybrid':
                    bq[good] = q[good]
                elapsed = (process_time_ns()-begin)*1e-9
                if elapsed>budget:
                    return best,used,starts,steps
                best,used = new,elapsed
                if mode=='depth':
                    starts,steps = 1,k
                    if np.max(s-prev)<1e-10:
                        return best,used,starts,steps
                elif len(seen)==1:
                    starts,steps = 1,k
                else:
                    starts += 1
                    steps += k
            prev = s
        if mode=='depth' or len(seen)>=((n-3)*(n-2)//2)-1:
            break
    return best,used,starts,steps

def run(short,long,mode):
    with gzip.open('budget-'+mode+'.csv.gz','wt') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j score budget_s used_s starts steps'.split())
        for t,x,y,i,j,budget in pools(short,long):
            if t=='1B36':
                search(x,y,.025,mode)
            scores,used,starts,steps = search(x,y,budget,mode)
            assert starts and used<=budget
            for a,b,s in zip(i,j,scores):
                w.writerow([t,a,b,s,budget,used,starts,steps])
            print(t,starts,steps,round(used,3),flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])
