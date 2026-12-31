"""Audit asymmetric and equal-radius center rules at a member cutoff of 0.8 against saved test42 pair bounds."""
import csv
import gzip
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path

from benchmarks.consensus_groups import DATA, center_pair_bounds


def main():
    out = DATA.parent / 'metric_center'
    with gzip.open(DATA/'pairs.csv.gz','rt') as source, (out/'pairs.csv').open('w') as pairs:
        writer = csv.writer(pairs, lineterminator='\n')
        writer.writerow('target source i j center spoke_i spoke_j lower direct upper'.split())
        summary = []
        for target, group in groupby(csv.DictReader(source), key=lambda r:r['target']):
            rows = {(int(r['i']),int(r['j'])):r for r in group if r['scale']=='rna'}
            assert len(rows)==435
            for name in ('common','with_refinement'):
                direct = {k:float(v['common']) for k,v in rows.items()}
                if name=='with_refinement':
                    direct = {k:max(v,float(rows[k]['refined'])) for k,v in direct.items()}
                hits = center_pair_bounds(direct,.8)
                # A predeclared representative needs only its 29 direct comparisons.
                fixed = center_pair_bounds({k:v for k,v in direct.items() if 0 in k}, .8)
                assert set(fixed) <= set(hits)
                close = defaultdict(set)
                for (i,j),s in direct.items():
                    if s >= .95:
                        close[i].add(j)
                        close[j].add(i)
                equal_hits = {pair for neighbors in close.values() for pair in combinations(sorted(neighbors),2)}
                assert equal_hits <= hits.keys()
                degree = [len(v) for v in close.values()]
                for (i,j),(lower,center) in sorted(hits.items()):
                    a,b = (direct[tuple(sorted((k,center)))] for k in (i,j))
                    upper = float(rows[i,j]['match'])
                    assert lower >= .8 and lower <= upper+1e-12
                    writer.writerow([target,name,i,j,center,a,b,lower,direct[i,j],upper])
                summary.append([target,name,sum(degree)//2,sum(v>=2 for v in degree),
                                max(degree,default=0)+1,len(hits),
                                sum(direct[k]<.8 for k in hits),
                                sum(float(rows[k]['common'])<.8 for k in hits),len(fixed),len(equal_hits),len(list(combinations(close[0],2)))])
    assert len(summary)==84
    with (out/'targets.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target source spokes_at_095 centers_with_two_at_095 largest_star_at_095 inferred new_vs_source new_vs_common first_center_pairs equal_rule_pairs equal_rule_first_center_pairs'.split())
        w.writerows(summary)


if __name__=='__main__':
    main()
