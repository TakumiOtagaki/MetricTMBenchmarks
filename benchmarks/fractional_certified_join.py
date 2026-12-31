"""Join original-decimal negative decisions with independently verified feasible poses."""
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.fractional_pilot import DEST


def join(dest):
    with gzip.open(Path('results/extended_study/base_replay.csv.gz'),'rt') as f:
        decoy=[r for r in csv.DictReader(f) if r['integer_label']=='A']
    with (dest/'certified_summary.csv').open('w') as summary:
        wr=csv.writer(summary)
        wr.writerow('ensemble target pairs feasible_candidates certified_positive certified_negative undecided code_sha256 inline_agreement finer_negative finer_undecided finer_code_sha256'.split())
        for tag in ('test42','R2454','T1284'):
            with np.load(dest/(tag+'_certified_labels.npz')) as archive:
                for t in sorted(archive.files):
                    state=archive[t]
                    n=30 if tag=='test42' else 1000
                    i,j=np.triu_indices(n,1)
                    positive=np.zeros(len(i),dtype=bool)
                    if tag=='test42':
                        rows=[r for r in decoy if r['target']==t]
                    else:
                        with gzip.open(dest/(tag+'_positive_witnesses.csv.gz'),'rt') as f:
                            rows=list(csv.DictReader(f))
                        extra=dest/(tag+'_positive_boundary.csv')
                        if extra.exists():
                            with extra.open() as f:
                                rows.extend(csv.DictReader(f))
                    for r in rows:
                        x,y=int(r['i']),int(r['j'])
                        if not 0<=x<y<n:
                            raise ValueError('invalid witness indices')
                        p=n*x-x*(x+1)//2+y-x-1
                        if positive[p] or 5*int(r['numerator'])<4*int(r['denominator']):
                            raise ValueError('duplicate or insufficient pose witness')
                        positive[p]=True
                    if np.any(positive & (state!=1)):
                        raise ValueError('positive witness set not contained in candidate poses')
                    certified=np.where(positive,1,np.where(state==-1,-1,0)).astype(np.int8)
                    same=''
                    in_path=dest/(tag+'_certified_inline_labels.npz')
                    if in_path.exists():
                        with np.load(in_path) as full:
                            np.testing.assert_array_equal(certified,full[t])
                        same=1
                    extra_stats=['','','']
                    strong_path=dest/(tag+'_strong_labels.npz')
                    if strong_path.exists():
                        with np.load(strong_path) as full:
                            strong=full[t]
                        if np.any((strong==-1)&positive) or np.any((state==-1)&(strong!=-1)):
                            raise ValueError('incompatible negative certificate sets')
                        stricter=np.where(positive,1,np.where(strong==-1,-1,0)).astype(np.int8)
                        extra_stats=[np.count_nonzero(stricter==-1),np.count_nonzero(stricter==0),
                                     hashlib.sha256(stricter.tobytes()).hexdigest()]
                    wr.writerow([tag,t,len(i),np.count_nonzero(state==1),np.count_nonzero(positive),
                                 np.count_nonzero(state==-1),np.count_nonzero(certified==0),
                                 hashlib.sha256(certified.tobytes()).hexdigest(),same,*extra_stats])


if __name__=='__main__':
    join(DEST)
