"""Relate exact R2454 structural neighbors to deposited configurations, seeds and confidence scores."""
import argparse
import csv
import gzip
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from benchmarks.fractional_source_grids import check_archive


def extract(archive,out):
    import gemmi
    check_archive('R2454',archive)
    rows=[]
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.cif'):continue
            match=re.fullmatch(r'R2454_all_cifs/Model_(\d+)_(.+)_[^_]+_seed_(\d+)_sample_(\d+)_pred_(\d+)\.cif',member.name)
            if not match:raise ValueError(f'Unrecognized sampling filename {member.name}')
            block=gemmi.cif.read_string(tar.extractfile(member).read().decode()).sole_block()
            metric={str(row[0]):(str(row[1]),str(row[2])) for row in block.find(
                ['_ma_qa_metric.id','_ma_qa_metric.mode','_ma_qa_metric.name'])}
            scores=[str(row[1]) for row in block.find(['_ma_qa_metric_global.metric_id',
                                                       '_ma_qa_metric_global.metric_value'])
                    if metric[str(row[0])]==('global','pLDDT')]
            if len(scores)>1 or (scores and not 0<=float(scores[0])<=100):raise ValueError('Ambiguous or invalid global pLDDT')
            rows.append((int(match[1]),match[2],int(match[3]),int(match[4]),int(match[5]),scores[0] if scores else ''))
    if len(rows)!=9045 or len({r[0] for r in rows})!=len(rows):raise ValueError('Expected all 9,045 model IDs exactly once')
    with gzip.open(out,'wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('archive_id configuration seed sample pred global_pLDDT'.split());w.writerows(sorted(rows))


def analyze(labels,metadata,groups,folder):
    with gzip.open(metadata,'rt') as f:records={int(r['archive_id']):r for r in csv.DictReader(f)}
    with np.load(labels) as z:ids=z['id'];state=z['state']
    if set(records)!=set(ids):raise ArithmeticError('Graph and source metadata do not match')
    n=len(ids)
    with groups.open() as f:rosters=[list(map(int,r['members'].split())) for r in csv.DictReader(f)]
    q=np.array([float(records[a]['global_pLDDT'] or 'nan') for a in ids])
    cfg=np.array([records[a]['configuration'] for a in ids])
    seed=np.array([int(records[a]['seed']) for a in ids])
    choose=lambda v:v*(v-1)//2
    total=choose(n)
    batch=sum(choose(v) for v in Counter(zip(cfg,seed)).values())
    same=sum(choose(v) for v in Counter(cfg).values())
    categories=['same configuration and seed','same configuration, different seed','different configuration']
    possible=[batch,same-batch,total-same]
    by_state={}
    first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
    deg={}
    for s in (0,1):
        flat=np.flatnonzero(state==s);i=np.searchsorted(first,flat,side='right')-1;j=i+1+flat-first[i]
        same_cfg=cfg[i]==cfg[j]
        shared=same_cfg&(seed[i]==seed[j])
        by_state[s]=[int(shared.sum()),int(same_cfg.sum()-shared.sum()),int((~same_cfg).sum())]
        deg[s]=np.bincount(np.r_[i,j],minlength=n)
    with (folder/'provenance_pairs.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('sampling_relation','all_pairs','positive','open','fraction_lower','fraction_upper'))
        for name,allpairs,pos,u in zip(categories,possible,by_state[1],by_state[0]):
            w.writerow((name,allpairs,pos,u,pos/allpairs,(pos+u)/allpairs))
    with (folder/'maximum_group_confidence.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('group archive_id configuration seed global_pLDDT models_strictly_higher_pLDDT certified_degree open_degree'.split())
        index={int(k):i for i,k in enumerate(ids)}
        for g,roster in enumerate(rosters,1):
            for a in roster:
                i=index[a];w.writerow((g,a,cfg[i],seed[i],q[i],int((q>q[i]).sum()),deg[1][i],deg[0][i]))
    with (folder/'confidence_summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('configuration models distinct_seeds models_with_pLDDT pLDDT_q1 pLDDT_median pLDDT_q3 maximum_verified_degree median_verified_degree rank_correlation_degree_global_pLDDT'.split())
        for name in ['all',*sorted(set(cfg))]:
            m=np.ones(n,dtype=bool) if name=='all' else cfg==name
            subset=m&np.isfinite(q)
            rho=spearmanr(q[subset],deg[1][subset])[0] if subset.sum()>1 and len(set(deg[1][subset]))>1 else ''
            w.writerow((name,int(m.sum()),len(set(seed[m])),int(subset.sum()),*(np.percentile(q[subset],[25,50,75]) if subset.any() else ['']*3),int(max(deg[1][m])),float(np.median(deg[1][m])),rho))
    print('All pairs/positive/open by provenance:',list(zip(categories,possible,by_state[1],by_state[0])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('extract')
    for k in ('archive','out'):q.add_argument(k,type=Path)
    q=sub.add_parser('analyze')
    for k in ('labels','metadata','groups','folder'):q.add_argument(k,type=Path)
    a=p.parse_args()
    if a.cmd=='extract':extract(a.archive,a.out)
    else:analyze(a.labels,a.metadata,a.groups,a.folder)
