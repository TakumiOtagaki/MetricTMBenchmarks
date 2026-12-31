"""Join integer cutoff decisions to the rounded official display and local US-align output."""
import argparse
import csv
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path


def records(path):
    with path.open() as f:return list(csv.DictReader(f))


def summarize(results,output):
    labels=records(results/'casp16_cutoff80.csv')
    scores={r['model']:r for file in ('casp16_pose.csv','casp16_ribozyme.csv') for r in records(results/file)}
    counts=defaultdict(Counter)
    details={}
    for r in labels:
        if Fraction(r['tau_percent'])!=80 or r['label'] not in {'A','R'}:
            raise ValueError('incomplete 0.8 classification')
        if r['model'] in details:raise ValueError('duplicate submission')
        score=scores[r['model']]
        displayed=Fraction(r['displayed'])
        if displayed!=Fraction(score['official']):raise ValueError('different published score')
        yes=r['label']=='A'
        hits=[displayed>=Fraction(4,5),Fraction(score['local_usalign'])>=Fraction(4,5)]
        c=counts[r['target']]
        c.update({'submissions':1,'certified_qualifying':int(yes),'displayed_qualifying':int(hits[0]),
                  'local_qualifying':int(hits[1]),'displayed_only':int(hits[0] and not yes),
                  'certified_only_vs_display':int(yes and not hits[0]),
                  'local_disagreements':int(bool(hits[1])!=yes)})
        details[r['model']]=(yes,hits)
    if len(labels)!=1405 or len(counts)!=7:raise ValueError('unexpected CASP roster')
    with output.open('x') as f:
        keys=list(next(iter(counts.values())).keys())
        w=csv.DictWriter(f,['target',*keys],lineterminator='\n')
        w.writeheader()
        for target in sorted(counts):w.writerow({'target':target,**counts[target]})
    print(dict(sum(counts.values(),Counter())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('results','output'):p.add_argument(key,type=Path)
    a=p.parse_args();summarize(a.results,a.output)
