"""Join target-level native rank decisions and independently replay winner poses."""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from benchmarks.casp16_best_deep import read,microsites
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.closest_protein_replay import action,canonical_floor,dot
from benchmarks.fractional_positive_audit import d_lower


TARGETS=('R1261','R1262','R1263','R1264','R1221s2','R1224s2','R1289')


def exact_pose(x,y,q,t,d):
    n=dot(q,q)
    site_units=10**15
    total=0
    for px,py in zip(x,y):
        delta=[Fraction(a,n)+b-c for a,b,c in zip(action(px,q),t,py)]
        score=d*d/(d*d+dot(delta,delta))
        total+=score.numerator*site_units//score.denominator
    return Fraction(total,len(x)*site_units)


def table(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def run(root,folder,out):
    with out.open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('target eligible eligible_geometries top_model feasible_lower_floor12 qualifying_cutoff_num qualifying_cutoff_den top_congruent_models other_open_models other_open_geometries official_top_display official_top_count top_group_original_score ranking_status'.split())
        for target in TARGETS:
            scores=folder/('casp16_pose.csv' if target.startswith('R126') else 'casp16_ribozyme.csv')
            original,source,y=read(root,scores,target)
            stem=folder/('casp16_best_'+target)
            shallow=table(stem.with_suffix('.csv'))
            if target=='R1221s2':
                rows=table(folder/('casp16_best_'+target+'_deep.csv'))
                best,={r['top_model'] for r in rows}
                pose=original[best];ticks=10000
                tau,={Fraction(int(r['cutoff_numerator']),int(r['cutoff_denominator'])) for r in rows}
            else:
                rows=table(folder/('casp16_best_'+target+('_fine' if target=='R1263' else '_weight')+'.csv'))
                best,={r['top_model'] for r in rows};pose=next(r for r in rows if r['model']==best);ticks=10**6
                tau,={Fraction(int(r['cutoff_num']),int(r['cutoff_den'])) for r in rows}
            if set(original)!={r['model'] for r in rows} or len(original)!=len(rows):raise ValueError('deep roster mismatch')
            if set(original)!={r['model'] for r in shallow}:raise ValueError('shallow roster mismatch')
            keys={k:proper_key(microsites(v)) for k,v in source.items()}
            tops=sorted(k for k in original if keys[k]==keys[best])
            if tops!=sorted(r['model'] for r in rows if r['decision']=='top_geometry'):raise ValueError('geometry labels disagree')
            q=[int(pose[k]) for k in ['qx','qy','qz','qw']]
            t=[Fraction(int(pose[k]),ticks) for k in ['tx','ty','tz']]
            d=Fraction(d_lower(len(y),False,10**12),10**12)
            lower=exact_pose(source[best],y,q,t,d)
            if lower<tau:raise ValueError('incumbent cannot support the cutoff')
            opens={r['model'] for r in rows if r['decision']=='open'}
            for rel in folder.glob('casp16_best_'+target+'_stationary*.csv'):
                for r in table(rel):
                    if r['incumbent']!=best or tau<Fraction(int(r['cutoff_num']),int(r['cutoff_den'])):raise ValueError('relative incumbent mismatch')
                    if int(r['excluded']):opens={k for k in opens if keys[k]!=keys[r['competitor']]}
            official=Counter(Fraction(r['official']) for r in original.values())
            status='undecided' if opens else ('unique_submission' if len(tops)==1 else 'tied_submissions_one_geometry')
            writer.writerow([target,len(rows),len(set(keys.values())),best,canonical_floor(lower),tau.numerator,tau.denominator,
                             ' '.join(tops),' '.join(sorted(opens)),len({keys[k] for k in opens}),f'{float(max(official)):.3f}',
                             official[max(official)],original[best]['official'],status])
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','folder','out'):p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.root,a.folder,a.out)
