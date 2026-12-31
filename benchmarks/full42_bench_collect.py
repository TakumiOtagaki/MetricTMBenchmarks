"""Assemble timings, counts and ID-level comparison. No oracle used to guide search."""
import csv
import gzip
from pathlib import Path
import sys
import numpy as np
from benchmarks.full42_bench_rk import TAU,PAIR


def collect(work,dest,nshards):
    with open('results/review-1221/updates.csv') as f:
        targets = list(csv.DictReader(f))
    assert len(targets)==42
    rows = []
    dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(dest/'pairs.csv.gz','wt') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j us_score direct screen'.split())
        for row in targets:
            t = row['target']
            us = np.zeros(len(PAIR))
            sec = 0.
            for k in range(nshards):
                with np.load(work/f'{t}.{k}.npz') as p:
                    np.testing.assert_array_equal(p['pairs'],PAIR[k::nshards])
                    us[k::nshards] = p['scores']
                    sec += float(p['sec'])
            assert (us>0).all()
            with np.load(work/f'{t}.rk.npz') as p:
                a,b = p['direct'],p['screen']
                hits = p['scores']>=TAU
                first = np.where(hits.any(axis=1),hits.argmax(axis=1)+2,0)
                np.testing.assert_array_equal(a,first)
                np.testing.assert_array_equal(b>0,a>0)
                np.testing.assert_array_equal(b[b>=2],a[b>=2])
                vals = [int(np.count_nonzero(hits[:,k])) for k in range(11)]
                rows.append([t,int(row['length']),len(PAIR),sec,float(p['direct_s']),float(p['screen_s']),
                             sum(us>=TAU),sum((us>=TAU)&(a==0)),*vals,
                             sum(b==1),sum(b==-1),sum(b==2),sum(b>2),sum(b==0)])
                w.writerows((t,i,j,v,x,y) for (i,j),v,x,y in zip(PAIR,us,a,b))
    header = ('target L pairs us_cpu_s direct_cpu_s screen_cpu_s us_hits us_only '+
              ' '.join('k'+str(k) for k in range(11))+' shared excluded ordinary reweighted open').split()
    with open(dest/'summary.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    assert sum(r[2] for r in rows)==481992
    for k,column in zip(header[2:],list(zip(*rows))[2:]):
        print(k,sum(column))


if __name__=='__main__':
    collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
