"""Compare majority base-pair calls for prespecified cliques, all models and size controls."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:return list(csv.DictReader(f))


def overlap(truth,called):
    tp=int((truth&called).sum()); n=int(truth.sum());k=int(called.sum())
    return tp, k-tp, n-tp, 2*tp/(n+k) if n+k else float('nan')


def run(a):
    rng=np.random.default_rng(a.seed)
    models=read(a.annotation/'models.csv')
    pairs=read(a.annotation/'edges.csv.gz')
    roster=[r for r in read(a.results/'casp16_consensus.models.csv') if r['status']=='included']
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    with (out/'summary.csv').open('x') as s,gzip.open(out/'calls.csv.gz','xt') as c:
        sw=csv.writer(s,lineterminator='\n');cw=csv.writer(c,lineterminator='\n')
        sw.writerow('target subset pool_models clique_models roster_size clique_roster_size cutoff group_tp group_fp group_fn group_f1 pool_tp pool_fp pool_fn pool_f1 random_draws random_q05 random_median random_q95 draws_at_least_clique'.split())
        cw.writerow('target subset i j family observed pool_votes pool_models clique_votes clique_models'.split())
        for target in sorted({r['target'] for r in models}):
            allrows=[r for r in models if r['target']==target and r['group']!='native']
            expected={r['model'] for r in roster if r['target']==target}
            if len(allrows)!=len(expected) or {r['model'] for r in allrows}!=expected:raise ValueError('incomplete prediction vote roster')
            names=sorted(r['model'] for r in allrows if int(r['evaluated']))
            members={r['model'] for r in allrows if r['group']=='1'}
            chosen=np.flatnonzero([n in members for n in names])
            if not len(chosen):raise ValueError('no evaluable clique members')
            random=[rng.choice(len(names),len(chosen),replace=False) for _ in range(a.draws)]
            for subset in ('canonical_cWW','other_typed','all_typed'):
                rows=[r for r in pairs if r['target']==target and
                     (subset=='all_typed' or int(r['canonical_cww'])==(subset=='canonical_cWW'))]
                features=sorted({(int(r['i']),int(r['j']),r['family']) for r in rows})
                cols={f:j for j,f in enumerate(features)}
                modelno={name:i for i,name in enumerate(names)}
                support=np.zeros((len(names),len(cols)),np.int8)
                truth=np.zeros(len(cols),bool)
                for r in rows:
                    j=cols[int(r['i']),int(r['j']),r['family']]
                    if r['model']=='experimental':truth[j]=True
                    else:support[modelno[r['model']],j]=1
                poolvotes=support.sum(axis=0);cliquevotes=support[chosen].sum(axis=0)
                for j,feat in enumerate(features):
                    cw.writerow((target,subset,*feat,int(truth[j]),poolvotes[j],len(names),cliquevotes[j],len(chosen)))
                rand_votes=np.stack([support[draw].sum(axis=0) for draw in random])
                for rule in ('strict_majority','two_thirds','one_third'):
                    def vote(v,n):
                        if rule=='strict_majority':return 2*v>n
                        return 3*v>=(2 if rule=='two_thirds' else 1)*n
                    group=overlap(truth,vote(cliquevotes,len(chosen)))
                    whole=overlap(truth,vote(poolvotes,len(names)))
                    rv=vote(rand_votes,len(chosen))
                    num=2*(rv&truth[None,:]).sum(axis=1)
                    den=rv.sum(axis=1)+truth.sum()
                    scores=np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)
                    finite=scores[np.isfinite(scores)]
                    bounds=np.quantile(finite,[.05,.5,.95]) if len(finite) else [float('nan')]*3
                    sw.writerow((target,subset,len(names),len(chosen),len(expected),len(members),rule,
                                 *group,*whole,len(random),*bounds,int((finite>=group[3]).sum())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('results','annotation','output'):p.add_argument(name,type=Path)
    p.add_argument('--seed',type=int,default=20261207)
    p.add_argument('--draws',type=int,default=1000)
    a=p.parse_args()
    if a.draws<1:p.error('positive number of draws required')
    run(a)
