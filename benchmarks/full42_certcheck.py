"""Merge completed verifier shards and check the independent 30-model subset."""
import csv
import gzip
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import sys
from benchmarks.full42_cert import tasks

work=Path(sys.argv[1])
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path('results/full42')
labels={}
cpu=Counter()
for idx,(t,r,n) in enumerate(tasks(work)):
    with (work/'cert'/f'{idx}.csv').open() as f:
        for row in csv.reader(f):
            assert row[0]==t and row[3] in ('A','R','U')
            key=t,int(row[1]),int(row[2])
            assert key not in labels
            labels[key]=row[3:]
    with (work/'cert'/f'{idx}.time').open() as f:
        name,num,cost,*_=next(csv.reader(f))
        assert name==t and int(num)==idx
        cpu[t]+=float(cost)
from benchmarks.full42_certfinish import finish
with (out/"completion.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("target i j extra_cpu_s qx qy qz qw tx ty tz approximate_lower rotations translations".split())
    for key in sorted(labels):
        if labels[key][0]=="U":
            labels[key],row=finish(work,*key)
            w.writerow(row)
            print(key,labels[key],row[-3:])
models={r['sha256']:(r['target'],int(r['id'])) for r in csv.DictReader((out/'models.csv').open())}
assert len(models)==42*152
keys={(t,i,j) for t in cpu for i,j in combinations(range(152),2)}
assert len(keys)==481992 and keys==labels.keys()
small=defaultdict(list)
for row in csv.DictReader(open('results/test42/manifest.csv')):
    if row['status']=='ok':
        t,i=models[row['sha256']]
        assert t==row['target']
        small[t].append(i)
with gzip.open('results/extended_study/test42_oracle.pairs.csv.gz','rt') as f:
    check=0
    for row in csv.DictReader(f):
        t=row['target']
        i,j=sorted(small[t][int(row[k])] for k in ['i','j'])
        assert labels[t,i,j][0]==row['decision']
        check+=1
    assert check==18270
with gzip.open(out/'certified.csv.gz','wt') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('target i j decision stage'.split())
    for key in sorted(labels):
        w.writerow([*key,*labels[key]])
stages=sorted({v[1] for v in labels.values()})
with (out/'certified-summary.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['target','cpu_s','A','R','U',*stages])
    for t in sorted(cpu):
        counter=Counter(x for i,j in combinations(range(152),2) for x in labels[t,i,j])
        w.writerow([t,cpu[t],*(counter[k] for k in ['A','R','U',*stages])])
print(sum(cpu.values()),Counter(tuple(v) for v in labels.values()))
