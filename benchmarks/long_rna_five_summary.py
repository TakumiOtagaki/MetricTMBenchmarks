"""Audit the phase labels by ID and summarize both timed repetitions."""
import csv
import gzip
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.kabsch_framework_ablation import digest


def main():
    folder=Path('results/long-rna-five-start')
    prev=Path('results/long-rna-pools')
    verdict={}
    for name in ['certificates','assignment-bounds','assignment-full-bounds']:
        with gzip.open(prev/(name+'.csv.gz'),'rt') as f:
            for r in csv.DictReader(f):
                k=r['target'],int(r['i']),int(r['j'])
                if k in verdict:
                    raise ValueError(k)
                verdict[k]=1 if r.get('kind')=='lower' else -1
    with Path('results/long-rna-closure/pairs.csv').open() as f:
        for r in csv.DictReader(f):
            k=r['target'],int(r['i']),int(r['j'])
            assert k not in verdict and r['final_verdict']=='reject'
            verdict[k]=-1
    assert Counter(verdict.values())=={1:133,-1:57247}
    with (prev/'framework-kabsch-ablation.csv').open() as f:
        originals={r['target']:r for r in csv.DictReader(f) if r['arm']=='combined' and r['tau']=='4/5'}
    totals=[Counter(),Counter()]
    for t,r in sorted(originals.items()):
        with np.load(folder/f'{t}-labels.npz') as z:
            label=z['labels']
        i,j=np.triu_indices(152,1)
        truth=np.array([verdict[t,a,b] for a,b in zip(i,j)])
        assert np.all(label[label!=0]==truth[label!=0]) and np.all(truth[label==0]==-1)
        assert (digest(label==1),digest(label==-1))==(r['accepted_sha256'],r['excluded_sha256'])
        with (folder/f'{t}.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==4 and {(int(v['rep']),int(v['screened'])) for v in rows}=={(a,b) for a in [1,2] for b in [0,1]}
        for screen in [0,1]:
            data=[v for v in rows if int(v['screened'])==screen]
            for key in ['pairs','positive','negative','open','shared_accept','fitted_pairs','starts','updates']:
                assert data[0][key]==data[1][key]
                totals[screen][key]+=int(data[0][key])
            for rep,v in enumerate(data,1):
                totals[screen][f'rep{rep}_cpu_s']+=float(v['cpu_s'])
            totals[screen]['mean_cpu_s']+=mean(float(v['cpu_s']) for v in data)
    with (folder/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['screened',*totals[0].keys()],lineterminator='\n')
        w.writeheader()
        for screen,v in enumerate(totals):
            w.writerow(dict(v,screened=screen))


if __name__=='__main__':
    main()
