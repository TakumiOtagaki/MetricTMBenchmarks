"""Matched CPU comparison against US-align. Run beside the saved measurements."""
import csv
import gzip
import sys
import numpy as np

def keyed(p):
    with (gzip.open if p.endswith('.gz') else open)(p,'rt') as f:
        rows = list(csv.DictReader(f))
    out = {(r['target'],r['i'],r['j']):r for r in rows}
    assert len(out)==len(rows)
    return out

short = keyed('scores.csv.gz')
long = keyed('long.csv')
allpairs = {**short,**long}
truth = keyed('../../results/extended_study/test42_oracle.pairs.csv.gz')
assert len(allpairs)==18320 and truth.keys()==short.keys()
results = []
losses = []
for mode in sys.argv[1:] or ['depth','starts','hybrid']:
    run = keyed('budget-'+mode+'.csv.gz')
    assert run.keys()==allpairs.keys()
    for name,group in [('short',short),('long',long)]:
        per = {k[0]:run[k] for k in group}
        assert all(float(r['used_s'])<=float(r['budget_s']) for r in per.values())
        cpu,budget = [sum(float(r[m]) for r in per.values()) for m in ['used_s','budget_s']]
        starts = [int(r['starts']) for r in per.values()]
        keys = list(group)
        us = np.array([float(group[k]['US']) for k in keys])
        rk = np.array([float(run[k]['score']) for k in keys])
        prev = np.array([float(group[k]['10' if name=='short' else 'single']) for k in keys])
        d = rk-us
        win,loss = d>.001,d<-.001
        if name=='short':
            yes = np.array([truth[k]['decision']=='A' for k in keys])
            assert np.all((rk>=.8)<=yes)
        for idx in np.flatnonzero(loss):
            losses.append([mode,name,*keys[idx],us[idx],rk[idx],d[idx]])
        row = [mode,name,round(cpu,4),round(budget,4),min(starts),np.median(starts),max(starts),
               sum(win),sum(~(win|loss)),sum(loss),sum(d<-.01),sum((prev-us<-.001)&loss),
               sum(rk>=.8),np.median(d),d.min(),d.max()]
        print(*row)
        print('worst',keys[d.argmin()],us[d.argmin()],rk[d.argmin()])
        results.append(row)
if not sys.argv[1:]:
    for path,cols,data in [('budget-summary','mode pool CPU_s limit_s min_starts med_starts max_starts wins close losses losses_over_01 persistent_losses hits median_delta min_delta max_delta',results),
                           ('budget-losses','mode pool target i j US RK delta',losses)]:
        with open(path+'.csv','w') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(cols.split())
            w.writerows(data)
