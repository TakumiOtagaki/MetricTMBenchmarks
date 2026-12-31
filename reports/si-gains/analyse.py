"""Join the exact same pairs, check previous runs and summarize within-pair changes."""
import csv, gzip, sys
from itertools import combinations
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
def key(r):
    return (r['target'],int(r['i']),int(r['j']))
def read(name):
    with gzip.open(name,'rt') as f:
        rows=list(csv.DictReader(f))
    data={key(r):r for r in rows}
    assert len(rows)==len(data)==18270
    return data

def merge(work):
    rows=[]
    for file in sorted((work/'rows').glob('*.csv')):
        with file.open() as f:
            rows.extend(csv.DictReader(f))
    with (here/'intervals.csv.gz').open('wb') as out:
        text=','.join(rows[0])+'\n'+''.join(','.join(r.values())+'\n' for r in sorted(rows,key=key))
        out.write(gzip.compress(text.encode(),mtime=0))

def data():
    a,b=[read(here.parent/'kabsch-scaling'/(f+'.csv.gz')) for f in ('scores','polish')]
    c=read(here/'intervals.csv.gz')
    targets={k[0] for k in a}
    assert len(targets)==42
    assert a.keys()==b.keys()==c.keys()=={(t,i,j) for t in targets for i,j in combinations(range(30),2)}
    keys=sorted(a)
    arr=lambda d,z:np.array([float(d[k][z]) for k in keys])
    v={z:arr(c,z)/1e12 for z in ('K','RK','B','U','raw','five')}
    v.update(US=arr(a,'US'),US10=arr(b,'US10'),L=arr(a,'L'))
    assert np.array_equal(v['L'],arr(c,'L'))
    for name,x in [('K',arr(a,'0')),('RK',arr(a,'10')),('five',arr(a,'five')),('US',arr(b,'US'))]:
        assert abs(v[name]-x).max()<1e-8, name
        print(name,'max abs difference',abs(v[name]-x).max())
    assert np.all(v['B']>=v['RK']) and np.all(v['U']>=v['B'])
    assert np.all(v['U']+1e-9>=np.maximum(v['US10'],v['five']))
    for start,end in [('K','RK'),('US','US10'),('K','B'),('RK','B'),('US','B'),('US10','B'),('five','B')]:
        delta=v[end]-v[start]
        print(start,end,'median endpoints', np.median(v[start]),np.median(v[end]),'delta',np.round(np.quantile(delta,[0,.1,.25,.5,.75,.9,1]),6),'counts >=.01,.05,.10, <=-.01',*[sum(delta>=t) for t in (.01,.05,.1)],sum(delta<=-.01))
    return v
if __name__=='__main__':
    if len(sys.argv)>1: merge(Path(sys.argv[1]))
    data()
