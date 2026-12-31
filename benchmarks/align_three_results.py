"""Audit raw and pooled hits. Each digit records a cutoff passed after ten fits."""
import csv
import gzip
from pathlib import Path
import sys
import numpy as np
from benchmarks.align_three import RULES, PAIR


def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def aggregate(work,out):
    with open('results/full42-bench/summary.csv') as f:
        ref=list(csv.DictReader(f))
    summary=[]
    timings=[]
    with gzip.open('results/full42/certified.csv.gz','rt') as f, gzip.open(out/'hits.csv.gz','wt') as h:
        truth=csv.DictReader(f)
        w=csv.writer(h,lineterminator='\n')
        w.writerow(['target','i','j',*RULES])
        for r in ref:
            t=r['target']
            z=np.zeros((3,2,len(PAIR)))
            times=np.zeros(3)
            for k in range(16):
                with np.load(work/f'{t}-{k}.npz') as part:
                    z[:,:,k::16]=part['scores']
                    times+=part['times']
            timings.append(dict(target=t,L=int(r['L']),**dict(zip(RULES,times))))
            assert np.isfinite(z).all() and (z>=0).all() and (z<=1+1e-10).all()
            assert np.all(np.diff(z[:,0,:],axis=0)>=-1.e-9)
            assert np.all(z[:,1]>=z[:,0]-1.e-9)
            assert (z[0,0]>=.8).sum()==int(r['k0'])
            thresholds=[.6,.7,.8]
            flags=sum((z[:,1]>=cut).astype(int) for cut in thresholds)
            for (i,j),levels in zip(PAIR,flags.T):
                v=next(truth)
                assert (v['target'],int(v['i']),int(v['j']))==(t,i,j)
                assert (v['decision']=='A')==(levels[0]==3)
                w.writerow([t,i,j,*levels])
            for cut in thresholds:
                raw=z[:,1]>=cut
                carry=np.maximum.accumulate(raw,axis=0)
                row=dict(target=t,L=int(r['L']),tau=cut,pairs=len(PAIR))
                for k,key in enumerate(RULES):
                    row[key]=int(raw[k].sum())
                    row[key+'_union']=int(carry[k].sum())
                    row[key+'_below_union']=len(PAIR)-row[key+'_union']
                summary.append(row)
        assert next(truth,None) is None
    write(out/'by_target.csv',summary)
    write(out/'cpu.csv',timings)
    total=[]
    for cut in thresholds:
        row={'tau':cut}
        for key in list(summary[0])[3:]:
            row[key]=sum(r[key] for r in summary if r['tau']==cut)
        total.append(row)
        print(row)
    write(out/'summary.csv',total)
    print('CPU seconds', [sum(r[k] for r in timings) for k in RULES])


def estimate(out):
    with (out/'pilot.csv').open() as f:
        pilot=list(csv.DictReader(f))
    estimates=[]
    for tau in ['0.6','0.7','0.8']:
        data=[r for r in pilot if r['tau']==tau]
        assert len(data)==40
        est=dict(tau=tau,eligible=sum(int(r['stratum_pairs']) for r in data)//5)
        for method in ['ordered','free']:
            est[method+'_ideal_16h']=sum(int(r['stratum_pairs'])*float(r[method+'_cpu'])
                                          for r in data)/5/3600/16
        estimates.append(est)
    write(out/'pilot_estimate.csv',estimates)


if __name__=='__main__':
    work,out=map(Path,sys.argv[1:])
    estimate(out)
    aggregate(work,out)
