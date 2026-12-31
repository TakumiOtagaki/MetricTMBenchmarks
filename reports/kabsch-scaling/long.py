"""Score the same 50 full-length pairs from the length sweep with multiple starts."""
import csv
from pathlib import Path
import sys
import numpy as np
from measure import targets, rna_scale
from test42 import multi

with open('long.csv','w') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow('target L i j US single five'.split())
    for t in targets:
        xyz = np.load(Path(sys.argv[1])/(t+'.npz'))['xyz'].astype(float)
        n = xyz.shape[1]
        pairs = {}
        with open(t+'.csv') as g:
            for r in csv.DictReader(g):
                if int(r['L'])==n and r['repeat']=='0':
                    pairs.setdefault((int(r['i']),int(r['j'])),{})[r['method']] = float(r['score'])
        assert len(pairs)==10
        i,j = np.array(list(pairs)).T
        for (a,b),s in zip(pairs,multi(xyz[i],xyz[j],rna_scale(n))):
            scores = pairs[a,b]
            assert s>=scores['RK10']-1e-9
            w.writerow([t,n,a,b,scores['US'],scores['RK10'],s])
