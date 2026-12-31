"""Recompute manuscript counts from archived evidence without downloading coordinates."""
from collections import Counter
import csv
from fractions import Fraction
import gzip
import json
from math import comb
from pathlib import Path
import statistics
import hashlib
import sys

import networkx as nx
import numpy as np
from protein_counts import count

if not __debug__:
    sys.exit("Run with Python assertions enabled.")
root = Path("results")
ext = root/"extended_study"


def rows(path):
    path = Path(path)
    with (gzip.open if path.suffix=='.gz' else open)(path, 'rt') as f:
        yield from csv.DictReader(f)


def key(row):
    return row['target'],int(row['i']),int(row['j'])


def rna():
    totals = Counter()
    stages = Counter()
    targets = set()
    positive = set()
    seen = np.zeros((42,152,152),bool)
    ids = {r['target']:i for i,r in enumerate(rows(root/'full42-bench/summary.csv'))}
    for x,y in zip(rows(root/'full42-bench/pairs.csv.gz'),rows(root/'full42/certified.csv.gz'),strict=True):
        t,i,j = key(x)
        assert key(y)==(t,i,j) and 0<=i<j<152 and not seen[ids[t],i,j]
        seen[ids[t],i,j] = True
        targets.add(t)
        accepted = y['decision']=='A'
        assert y['decision'] in ('A','R')
        assert (int(x['direct'])>0)==(int(x['screen'])>0)==accepted
        if accepted:
            positive.add((t,i,j))
        if float(x['us_score'])>=0.8:
            assert accepted
            totals['US']+=1
        totals['screen_reject']+=int(x['screen'])<0
        totals['screen_open']+=int(x['screen'])==0
        stages[y['stage']]+=1
    assert len(targets)==42 and seen.sum()==481992 and len(positive)==27052
    assert totals==dict(US=25993,screen_reject=336230,screen_open=118710)
    times=[sum(float(r[k]) for r in rows(root/'full42-bench/summary.csv'))
           for k in ['us_cpu_s','direct_cpu_s','screen_cpu_s']]
    times.append(sum(float(r['cpu_s']) for r in rows(root/'full42/certified-summary.csv'))+
                 sum(float(r['extra_cpu_s']) for r in rows(root/'full42/completion.csv')))
    print('Table 1: 481992 pairs, 27052 accepted, 454940 rejected.',dict(totals))
    print('Recorded CPU seconds:',[round(t,2) for t in times])
    print('Figure 2:',dict(stages))
    assert [round(t,2) for t in times]==[1752.95,37.23,14.95,5652.97]
    for file,prefix in [('summary','k'), ('polish','us')]:
        trace=list(rows(root/f'full42-bench/{file}.csv'))
        counts=[sum(int(r[prefix+str(i)]) for r in trace) for i in range(11)]
        assert counts==sorted(counts) and counts[6:]==[27052]*5
        print('S9:',prefix,counts)
    nodes=list(rows(root/'full42/score-nodes.csv'))
    assert len(nodes)==16510
    print('S8: score nodes',sum(int(r['nodes']) for r in nodes))
    ablation=list(rows(root/'molframe-bounds/counts.csv'))
    both,metric,group,simple=[sum(int(r[k]) for r in ablation)
                              for k in ('both','metric_only','grouping_only','simple8')]
    assert (both+metric,both+group,simple)==(336230,233217,205485)
    print('Rejections: two-residue, grouping, simplified',both+metric,both+group,simple)
    models={r['sha256']:(r['target'],int(r['id'])) for r in rows(root/'full42/models.csv')}
    small={t:[] for t in targets}
    for r in rows(root/'test42/manifest.csv'):
        if r['status']=='ok':
            t,i=models[r['sha256']]
            assert t==r['target']
            small[t].append(i)
    assert all(len(set(g))==30 for g in small.values())
    a=set()
    for r in rows(ext/'test42_oracle.pairs.csv.gz'):
        t,i,j=key(r)
        ij=sorted([small[t][i],small[t][j]])
        assert r['decision']==('A' if (t,*ij) in positive else 'R')
        if r['decision']=='A':
            a.add(key(r))
    assert len(a)==982
    return a


def recovery(a):
    assert a=={key(r) for r in rows(root/'test42/pairs.csv.gz')
               if r['scale']=='rna' and max(float(r['common']),float(r['refined']))>=.8}
    comps=list(rows(ext/'comparator_pairs.csv.gz'))
    scores=list(rows('reports/kabsch-scaling/scores.csv.gz'))
    assert len(comps)==len(scores)==len(set(map(key,scores)))==18270
    assert set(map(key,comps))==set(map(key,scores))
    us={key(r) for r in scores if float(r['US'])>=.8}
    assert len(us)==949 and us<=a
    print('Table 2: returned / qualifying; MetricTM 982/982, US-align 949/949')
    for k,num,hits in [('qTMclust',872,824),('RiboSeek@1',942,195),
                       ('RiboSeek@5',4046,594),('RiboSeek@10',8231,791)]:
        s={key(r) for r in comps if int(r[k])}
        assert (len(s),len(a&s))==(num,hits)
        print(k,len(s),len(a&s))
    remaining=list(rows(root/'resolve42/pairs.csv'))
    assert len(set(map(key,remaining)))==4432 and all(r['decision']=='R' for r in remaining)
    print('S2: 4432 remaining pairs rejected')


def proteins():
    roster=list(rows(ext/'protein_replication/roster.csv'))
    sums=Counter()
    print('Table 3: PDB, pool, sites, structures, pairs, accepted, rejected')
    for t in ('1AUD','1EKZ','1RGO','2L5D'):
        for pool in ('predictions','nmr'):
            result=count(roster,t,pool)
            print(t,pool,*result)
            sums[pool]+=result[-2]
    assert sums==dict(predictions=24026,nmr=901)
    r,=rows(ext/'protein_replication/group_nearest_TM.csv')
    assert r['excluded_at_upper']=='1800' and Fraction(r['tested_upper'])==Fraction(785,1000)
    print('PAZ: 1800 cross-pool exclusions at 0.785')


def trees():
    costs=Counter()
    for t in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
        for r in rows(root/f'tree-controls/{t}-cut.csv'):
            costs[r['mode']]+=float(r['cpu_s'])
            costs[r['mode']+'_merges']+=int(r['merges'])
            costs[r['mode']+'_pairs']+=int(r['directly_scored'])
    assert costs['screen_merges']==costs['all_merges']==56
    assert costs['screen_pairs']==1578 and costs['all_pairs']==57380
    print('Figure 4 / S4: recorded CPU seconds, pairs and merges',dict(costs))
    print('S5: one / four pivot guarantees')
    for n in [1542,2915,3396]:
        q=list(rows(root/f'long-rna-trees/RNA3DB-{n}-certificate.csv'))
        values=[int(r['min_score_lower_num'])/int(r['min_score_lower_den']) for r in q[:2]]
        assert values[0]<=values[1]
        print(n,*values)


def groups():
    folder=Path('reports/followup/md/R2454/full_graph')
    graph=nx.Graph()
    edges=list(rows(folder/'archive_positive_pairs.csv.gz'))
    graph.add_edges_from((int(r['archive_i']),int(r['archive_j'])) for r in edges)
    meta=json.loads((folder/'archive_complete.json').read_text())
    with np.load(folder/'archive_complete.npz') as z:
        ids, labels = z['id'],z['state']
    assert len(set(ids))==9045 and len(labels)==comb(9045,2)
    assert hashlib.sha256(labels.tobytes()).hexdigest()==meta['sha256']
    assert np.count_nonzero(labels==-1)==meta['negative']
    # Map positive offsets back to rows in the strict upper triangle without
    # allocating two 40-million-element coordinate arrays.
    starts=np.cumsum(np.arange(len(ids),0,-1))-len(ids)
    pos=np.flatnonzero(labels==1)
    i=np.searchsorted(starts,pos,side='right')-1
    j=i+1+pos-starts[i]
    assert set(zip(ids[i],ids[j]))==set((min(x,y),max(x,y)) for x,y in graph.edges)
    print('S1: exclusions from distances',json.loads((folder/'fractional_source_replay.json').read_text())['all_source_negatives'])
    assert len(edges)==graph.number_of_edges()==meta['positive']==7067
    assert meta['open']==0 and meta['negative']+len(edges)==comb(9045,2)
    largest=max(map(len,nx.connected_components(graph)))
    groups={tuple(sorted(g)) for g in nx.find_cliques(graph) if len(g)>=7}
    expected={tuple(sorted(map(int,r['members'].split()))) for r in rows(folder/'maximum_confirmed_groups.csv')}
    assert groups==expected and len(groups)==3 and largest==2921
    print('R2454: 7067 edges; largest component',largest,'; maximum cliques:',sorted(groups))


def other():
    gap=list(rows('reports/gap-trace/pairs.csv'))
    widths=[float(r['U_final'])-float(r['B_final']) for r in gap]
    assert len(gap)==420 and min(widths)>=0 and sum(x<=.05 for x in widths)==196
    assert sum(x>.10 for x in widths)==148
    print('Figure 3: mean final gap',statistics.mean(widths))
    gains=[int(r['B'])-int(r['RK']) for r in rows('reports/si-gains/intervals.csv.gz')]
    assert len(gains)==18270 and min(gains)>=0 and sum(x>=10**11 for x in gains)==1967
    print('S10: 1967 improvements of at least 0.1 over single-start RK')
    flips=[]
    for r in rows(ext/'casp16_display_inversions_bracket.csv'):
        assert int(r['b_excluded']) and Fraction(r['lower_a'])>Fraction(int(r['tau_num']),int(r['tau_den']))
        if float(r['displayed_a'])<float(r['displayed_b']):
            flips.append(r['target'])
    assert flips==['R1261','R1263','R1264']
    print('S3: selected CASP16 inversions',flips)
    for r in rows(root/'align-three/summary.csv'):
        t=r['tau']
        part=[x for x in rows(root/'align-three/by_target.csv') if x['tau']==t]
        counts=[sum(int(x[k]) for x in part) for k in ('fixed','ordered','free')]
        assert len(part)==42 and counts==[int(r[k]) for k in ('fixed','ordered','free')]
        print('S6: fixed, ordered, unrestricted at',t,counts)
    search=list(rows(root/'align-rna/scores.csv'))
    for r in rows(root/'align-rna/counts.csv'):
        if r['pool']=='query':
            assert int(r['pairs'])==15387
            hits=sum(int(x[r['rule']+'_ticks'])>=int(float(r['tau'])*1e10)
                     for x in search if '1ehz_A' in (x['x'],x['y']))
            assert hits==int(r['alternating'])
            print('S7: 1EHZ',r['rule'],r['tau'],r['alternating'])


if __name__=='__main__':
    recovery(rna())
    proteins()
    trees()
    groups()
    other()
