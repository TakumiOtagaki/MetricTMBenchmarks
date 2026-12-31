"""Join the independent result tables by original IDs and check the published counts."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.r2454_compare_labels import run as compare_labels

import numpy as np


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def label_map(rows, field):
    pairs = {(row['target'],int(row['i']),int(row['j'])): row[field] for row in rows}
    check(len(pairs)==len(rows),'duplicate structure pair')
    return pairs


def verify(root):
    out=root/'results/extended_study'
    md=root/'reports/followup/md'
    test42=label_map(read(out/'test42_oracle.pairs.csv.gz'),'decision')
    targets = sorted({t for t,i,j in test42})
    expected={(t,i,j) for t in targets for i,j in combinations(range(30),2)}
    check(len(targets)==42 and set(test42)==expected,'incomplete decoy pool')
    check(Counter(test42.values())=={'A':982,'R':17288},'decoy graph')
    for variant in ('complete_run','complete_deep','complete_scorebox','complete_stationary','complete_directed','complete_hybrid'):
        check(label_map(read(out/variant/'pairs.csv'),'label')==test42,variant)
    known={(int(r['frame1']),int(r['frame2'])) for r in read(md/'xtc_lattice_scores.csv')}
    check(len(known)==13,'GCAA source-positive roster')
    elapsed=[]
    for name in ['gcaa_complete',*(f'gcaa_isolated_r{k}' for k in range(1,4))]:
        source=out/name
        unresolved=28560*28559//2
        total=Counter()
        stages=read(source/'stages.csv')
        for row in stages:
            check(int(row['input_pairs'])==unresolved,'GCAA stage input')
            A,R,U=map(int,(row['accepted'],row['rejected'],row['unresolved']))
            check(A+R+U==unresolved,'GCAA pair balance')
            total.update(A=A,R=R)
            unresolved=U
        check(not unresolved and not read(source/'open.csv'),'GCAA open pairs')
        poses=read(source/'positives.csv')
        check(len(poses)==13 and {(int(r['frame1']),int(r['frame2'])) for r in poses}==known,'GCAA positive IDs')
        check(all(5*int(r['lower_num'])>=4*int(r['lower_den']) for r in poses),'GCAA witness fractions')
        if name.startswith('gcaa_isolated'):
            elapsed.append(sum(float(r['wall_s']) for r in stages))
    with np.load(md/'R2454/certified_labels.npz') as archive:
        labels=archive['R2454']
    i,j=np.triu_indices(1000,1)
    r2454=read(md/'R2454/qualifying_pairs.csv')
    positive={(int(row['i']),int(row['j'])) for row in r2454}
    check(len(positive)==96 and set(zip(i[labels==1],j[labels==1]))==positive,'R2454 positive IDs')
    check(len(labels)==499500 and len(np.unique(labels))==2,'R2454 terminal labels')
    ranks=read(out/'casp16_native_ranks.csv')
    check(len(ranks)==7 and sum(int(x['eligible']) for x in ranks)==1405,'CASP eligibility')
    check(all(int(x['other_open_geometries'])==0 for x in ranks),'CASP competitors')
    ranks4=read(out/'casp16_display_inversions_bracket.csv')
    inversions=[]
    for row in ranks4:
        cutoff=Fraction(int(row['tau_num']),int(row['tau_den']))
        check(int(row['b_excluded']) and Fraction(row['lower_a'])>=cutoff,'CASP rank certificate')
        if Fraction(row['displayed_a'])<Fraction(row['displayed_b']):
            inversions.append(row['target'])
    check(len(ranks4)==4 and len(inversions)==3,'CASP displayed ordering')
    for row in ranks:
        check(Fraction(row['top_group_original_score'])==Fraction(row['official_top_display']),'winning display')
    counts={}
    for stem in ['nmr_standard_final','nmr_scale2_final']:
        nr=read(out/(stem+'.csv'))
        totals={k:sum(int(r[k]) for r in nr) for k in nr[0] if k not in ('target','conformers')}
        check(totals['native_open']==totals['model_native_open']==0,stem)
        check(totals['native_yes']+totals['native_no']==3391 and totals['model_native_yes']+totals['model_native_no']==13860,stem)
        counts[stem]=totals
    holdout=read(out/'nmr_holdout_standard_final.csv')
    holdout_counts={k:sum(int(r[k]) for r in holdout) for k in ('native_yes','native_no','native_open')}
    check(len(holdout)==263 and list(holdout_counts.values())==[3129,32451,0],'holdout NMR full graph')
    replayed=read(out/'nmr_holdout_standard_replayed.csv')
    check(len(replayed)==3129 and all(int(r['accepted']) for r in replayed),'holdout NMR witnesses')
    paired_holdout=[r for r in read(out/'nmr_holdout_paired_final.csv') if r['comparison']=='all_deposited']
    cross={k:sum(int(r[k]) for r in paired_holdout) for k in ('both_A','both_R','only_standard','only_fixed','ambiguous')}
    check(list(cross.values())==[3010,22755,119,9696,0],'two scales on the full holdout')
    def deposited_key(r):
        return (r['target'],r['kind'],int(r['a']),int(r['b']))
    positive2=set()
    for file in ('nmr_holdout_d2_initial_replayed','nmr_holdout_d2_firstbatch_source',
                 'nmr_holdout_d2_secondbatch_source','nmr_holdout_d2_lastbatch_source'):
        positive2.update(deposited_key(r) for r in read(out/(file+'.csv')) if int(r['accepted']))
    check(len(positive2)==12706,'fixed-scale holdout source witnesses')
    adk=read(md/'AdK/graph_summary.csv')
    check([(int(r['accepted']),int(r['rejected']),int(r['undecided'])) for r in adk]
          ==[(3307,1446,0),(1997,2756,0),(1222,3531,0)],'AdK graphs')
    critical=read(out/'nmr_critical.csv')
    replay=read(out/'nmr_critical_source.csv')
    check(len(replay)==len(critical)==263 and {r['target'] for r in replay}=={r['target'] for r in critical},'NMR cohort')
    check(all(int(r['accepted']) for r in replay),'NMR upper endpoints failed source replay')
    for specimen,total_pairs in [('T1284_full_closest',32316780),('AdK_full_closest',4753)]:
        summ,=read(out/(specimen+'.summary.csv'))
        check(int(summ['distinct_geometry_pairs'])==total_pairs and int(summ['tm_contenders'])==1,specimen)
    cutoff=read(out/'casp16_cutoff80_summary.csv')
    check(sum(int(r['certified_qualifying']) for r in cutoff)==123 and
          sum(int(r['displayed_only']) for r in cutoff)==2 and
          all(int(r['local_disagreements'])==0 for r in cutoff),'CASP cutoff and rounding')
    protein=read(out/'protein_replication/closest.csv')
    check(len(protein)==8 and all(int(r['rank_contenders_after_cover'])==1 for r in protein),'protein winners')
    different=[(r['system'],r['pool']) for r in protein if (r['tm_i'],r['tm_j'])!=(r['rmsd_i'],r['rmsd_j'])]
    check(different==[('2L5D','nmr')],'protein rank reversal')
    tops={}
    for cutoff_name,expected_count in [('90',4),('91',1)]:
        folder=out/('r2454_high'+cutoff_name)
        summary=json.loads((folder/'summary.json').read_text())
        selected=read(folder/'retained.csv')
        hits={(int(r['model_i']),int(r['model_j'])) for r in selected if r['label']=='A'}
        intervals=read(folder/'intervals.csv')
        check(len(hits)==expected_count and summary['pairs']==40901490 and
              summary['accepted']==len(hits) and not summary['unresolved'] and
              len(selected)==summary['fractional_survivors'],'R2454 cutoff counts')
        check(hits=={(int(r['model_i']),int(r['model_j'])) for r in intervals},'R2454 source witnesses')
        check(all(Fraction(int(r['improved_lower_floor12']),10**12)>=Fraction(int(cutoff_name),100) and
                  Fraction(r['upper_strict'])>Fraction(int(r['improved_lower_floor12']),10**12)
                  for r in intervals),'R2454 high-score intervals')
        tops[cutoff_name]=len(hits)
    check(hits=={(4303,4694)},'R2454 best-pair identification')
    graph=md/'R2454/full_graph'
    group=json.loads((graph/'k8_independent.json').read_text())
    check(group['maximum_compatible_group_size']==7 and group['eight_cliques']==609 and
          group['fresh_negative_edges']==65,'R2454 maximum')
    group_range={}
    for size in range(3,8):
        record=json.loads((graph/f'bottleneck_{size}.json').read_text())
        check(record['groups_not_excluded_at_upper']==0 and
              Fraction(record['attainable_score_floor12'],10**12)<Fraction(record['strict_upper']),
              'R2454 bottleneck bounds')
        group_range[size]=record['attainable_score_floor12']/1e12
    bp=read(out/'casp16_basepair_votes/summary.csv')
    interesting=[r for r in bp if r['subset']=='other_typed' and r['cutoff']=='strict_majority']
    check(len(bp)==63 and len(interesting)==7 and sum(int(r['pool_models']) for r in interesting)==299,'consensus roster')
    score_cmp=Counter()
    for r in interesting:
        def f1(which):
            tp,fp,fn=[int(r[which+'_'+suffix]) for suffix in ('tp','fp','fn')]
            value=Fraction(2*tp,2*tp+fp+fn)
            check(abs(float(value)-float(r[which+'_f1']))<1e-12,'consensus overlap')
            return value
        delta=f1('group')-f1('pool')
        score_cmp['up' if delta>0 else 'down' if delta<0 else 'same']+=1
    check(score_cmp=={'up':3,'down':2,'same':2},'base-pair majority sensitivity')
    graph_ref=json.loads((graph/'archive_summary.json').read_text())
    with np.load(graph/'archive_complete.npz') as full:
        state=full['state']
        archived=full['id']
    n=len(archived)
    check(n==9045 and len(state)==n*(n-1)//2 and
          np.array_equal(np.bincount(state+1,minlength=3),[40894423,0,7067]),'R2454 full graph')
    check(hashlib.sha256(state.tobytes()).hexdigest()==graph_ref['state_sha256'],'R2454 label digest')
    by_id={int(key):pos for pos,key in enumerate(archived)}
    aset=set()
    for row in read(graph/'archive_positive_pairs.csv.gz'):
        a,b=sorted([by_id[int(row['archive_i'])],by_id[int(row['archive_j'])]])
        k=a*(2*n-a-1)//2+b-a-1
        check(state[k]==1 and k not in aset,'R2454 edge identity')
        aset.add(k)
    check(len(aset)==7067,'R2454 full edge roster')
    rosters=[set(map(int,row['members'].split())) for row in read(graph/'maximum_confirmed_groups.csv')]
    check(len(rosters)==3 and all(len(g)==7 for g in rosters) and
          set.intersection(*rosters)=={487,5669,7514,7931},'R2454 groups')
    for row in read(graph/'group_persistence.csv'):
        k=int(row['members'])
        lo=Fraction(int(row['common_lower_num']),int(row['common_lower_den']))
        hi=Fraction(int(row['global_upper_num']),int(row['global_upper_den']))
        check(lo<hi and abs(float(lo)-group_range[k])<.0002,'simultaneous cutoff interval')
    scale_results=read(out/'gcaa_scale500/stages.csv')
    check(len(scale_results)==5 and all(int(r['U'])==0 and int(r['pairs'])==124750 for r in scale_results),
          'fixed 500-frame GCAA scale test')
    control=read(out/'casp16_voter_controls.csv')
    selected={(r['target'],r['metric'],r['voters']):r for r in control}
    for row in interesting:
        match=selected[row['target'],'other_typed','clique']
        check(all(int(match[k])==int(row['group_'+k]) for k in ('tp','fp','fn')),'alternative neighbourhood control')
    mo=read(out/'protein_replication/counts.csv')
    check(len([r for r in mo if r['pool']=='nmr'])==24 and
          all(int(r['open'])==0 for r in mo if r['pool']=='nmr'),'protein deposited graphs')
    with TemporaryDirectory() as scratch:
        checked = Path(scratch)/'summary.csv'
        compare_labels(out,graph/'archive_complete.npz',checked)
        check(checked.read_bytes()==(out/'r2454_comparison/summary.csv').read_bytes(),'matched R2454 subset comparisons')
    partitions = read(out/'r2454_comparison/qtm_counts.csv')
    for tag,yes in [('frozen1000',96),('enriched250',11)]:
        path = out/'r2454_comparison'
        roster = sorted(int(s) for s in (path/(tag+'.txt')).read_text().splitlines())
        groups = [list(map(int,s.split())) for s in (path/(tag+'-qtm-clusters.txt')).read_text().splitlines()]
        check(sorted(k for group in groups for k in group)==roster,'qTMclust partition')
        tested = [sorted((by_id[a],by_id[b])) for group in groups for a,b in combinations(group,2)]
        hits = sum(state[a*(2*n-a-1)//2+b-a-1]==1 for a,b in tested)
        rows = [r for r in partitions if r['pool']==tag]
        check(len(rows)==2 and all((int(r['pairs_in_clusters']),int(r['true_in_clusters']),int(r['true_outside']))
              ==(len(tested),hits,yes-hits) for r in rows),'qTMclust pair identity')
    native = read(out/'protein_replication/native_qualification.csv')
    check(sum(int(row['pool_geometries']) for row in native)==608 and all(int(row['open'])==0 for row in native),
          'complete protein agreement with deposited conformers')
    paz, = read(out/'protein_replication/group_nearest_TM.csv')
    check(int(paz['pair_count'])==int(paz['excluded_at_upper'])==1800 and
          Fraction(paz['attained_lower'])<Fraction(paz['tested_upper'])==Fraction(157,200), 'PAZ interval')
    independent=json.loads((graph/'independent_graph.json').read_text())
    check(independent['pairs']==len(state) and independent['different_labels']==0 and independent['sha256']==graph_ref['state_sha256'],
          'end-to-end R2454 reference reconstruction')
    data=out/'protein_replication'
    mix,=read(data/'2L5D_mixed_group.csv')
    check((int(mix['predictions']),int(mix['depositions']))==(30,20) and all(
          5*int(mix[k])>4*int(mix['denominator']) for k in ('weakest_PP_num','weakest_PN_num','weakest_NN_num')),
          'simultaneous PAZ prediction and NMR placement')
    frozen=read(data/'frozen_graph_inputs.csv')
    check(len(frozen)==56 and all(hashlib.sha256((data/r['input']).read_bytes()).hexdigest()==r['sha256']
                                 for r in frozen),'source digests for protein sweeps')
    check(len(mo)==48 and sum(int(r['open'])==0 for r in mo)==44,'protein graph completion')
    eight=[r for r in mo if r['cutoff']=='80']
    check(len(eight)==8 and sum(int(r['pairs']) for r in eight)==47987 and all(r['open']=='0' for r in eight),
          'all within-pool protein pairs at 0.8')
    recall=[r for r in read(graph/'usalign_reference_recall.csv') if r['tau']=='0.8']
    recovered={r['method']:int(r['attained']) for r in recall}
    check(recovered['best of both USalign output poses']==5415 and recovered['USalign reported forward']==5416 and
          recovered['Kabsch']==4072 and recovered['Kabsch + 1']==6282 and recovered['Kabsch + 10']==7067,
          'R2454 full positive-set recall')
    sample_sizes={int(r['k']):r for r in read(out/'r2454_sample_group_sizes.csv') if int(r['sample'])==1000}
    for k,groups,half in [(6,41,5263),(7,3,7817)]:
        row=sample_sizes[k]
        exact=Fraction(int(row['exact_num']),int(row['exact_den']))
        check(int(row['number_of_k_cliques'])==groups and int(row['minimum_n_for_half'])==half
              and Fraction(int(row['lower_num']),int(row['lower_den']))<=exact<=Fraction(int(row['upper_num']),int(row['upper_den'])),
              'sampling probability of a complete agreement group')
    seven=sample_sizes[7]
    expected=sum(Fraction(mult*comb(1000,k),comb(n,k)) for k,mult in ((7,3),(8,-1),(9,-1)))
    check(Fraction(int(seven['exact_num']),int(seven['exact_den']))==expected,'independent three-group inclusion-exclusion')
    return {'R2454_full':{'models':n,'accepted':7067,'rejected':40894423,'largest_groups':len(rosters)},
            'protein_graphs_complete':44,'protein_graphs_checked':48,'R2454_positive_pose_recovery':recovered,
            'holdout_paired_263':cross, 'complete_42_classifiers':6,'R2454_high_score_counts':tops,'R2454_group_lower':group_range,
            'CASP16_basepair_F1_comparison':dict(score_cmp),'independent_protein_pools':len(protein),
            'decoy42':dict(Counter(test42.values())), 'gcaa':dict(total), 'gcaa_wall_median_s':median(elapsed),
            'R2454_sample':{'pairs':len(i),'accepted':len(positive)}, 'CASP16':{'targets':len(ranks),'eligible':1405,
            'preselected_strict_inversions':inversions},'deposited_cohort_34':counts,'holdout_deposited_263':holdout_counts,'AdK':{r['tau_percent']:int(r['accepted']) for r in adk},
            'critical_scales_replayed':len(replay)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=json.dumps(verify(args.root),indent=2)+'\n'
    if args.output:
        args.output.write_text(report)
    else:
        print(report,end='')
