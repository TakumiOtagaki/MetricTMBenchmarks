"""Aggregate the timed runs, checking pair counts and per-pair decision digests."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path('results/scaling')
TARGETS = ['rna_puzzle_18_with_4PQV','rna_puzzle_21','T1284']


def summarize():
    cases = defaultdict(lambda: defaultdict(list))
    for target in TARGETS:
        files = [ROOT/(target+s) for s in ('.csv','_thresholds.csv','_repeat.csv')]
        if target=='T1284':
            files.append(ROOT/'T1284_full.csv')
        for file in files:
            with file.open() as f:
                for r in csv.DictReader(f):
                    key = r['target'],int(r['N']),float(r['tau'])
                    cases[key][r['policy']].append(r)
    with (ROOT/'timing_summary.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('target N tau repeats fit_first_s screen_first_s exhaustive_s fit_speedup exhaustive_speedup early_accept early_reject deferred accept reject unresolved'.split())
        for (target,n,tau),groups in cases.items():
            early = groups['screen_first'][0]
            nrep = 3 if n==1000 else 1
            allrows = [r for rows in groups.values() for r in rows]
            if any(len(rows)!=nrep for rows in groups.values()):
                raise ValueError('Missing timing repetition')
            if len({r['decision_hash'] for r in allrows})!=1:
                raise ValueError('Decision hashes differ')
            for r in allrows:
                if sum(int(r[k]) for k in ('accept','reject','unresolved'))!=n*(n-1)//2:
                    raise ValueError('Invalid decision counts')
            times = {k:median(float(r['seconds']) for r in rows) for k,rows in groups.items()}
            w.writerow([target,n,tau,nrep,times['fit_first'],times['screen_first'],times.get('exhaustive',''),
                        times['fit_first']/times['screen_first'],
                        times['exhaustive']/times['screen_first'] if 'exhaustive' in times else '',
                        *[early[k] for k in ('early_accept','early_reject','fit_pairs','accept','reject','unresolved')]])
    with (ROOT/'external_times.csv').open() as f:
        groups = defaultdict(list)
        for r in csv.DictReader(f):
            groups[r['target']].append(r)
    if set(groups)!=set(TARGETS) or any(len(rows)!=3 for rows in groups.values()):
        raise ValueError('Incomplete external benchmark')
    with (ROOT/'external_summary.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow('target N full_s hybrid_s speedup deferred disagreements'.split())
        for t,rows in groups.items():
            first,second = [median(float(r[k]) for r in rows) for k in ('full_seconds','hybrid_seconds')]
            if len({(r['deferred'],r['disagreements']) for r in rows})!=1:
                raise ValueError('Inconsistent threshold decisions across repetitions')
            w.writerow([t,rows[0]['N'],first,second,first/second,rows[0]['deferred'],rows[0]['disagreements']])


if __name__=='__main__':
    summarize()
