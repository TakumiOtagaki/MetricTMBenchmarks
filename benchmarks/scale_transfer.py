"""Transfer bounds between TM-score scales without fitting a new rigid motion."""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from benchmarks.certificate_audit import scale_interval
from benchmarks.nmr_archive_summary import read_graph,read_records

TAU=Fraction(4,5)


def moved_site(q,k):
    return k*k*q/(1+(k*k-1)*q)


def extreme_mean(s,k,L):
    m=(L*s).__floor__()
    return (m+moved_site(L*s-m,k))/L


def interval(l,u,klo,khi,L):
    lower=extreme_mean(l,klo,L) if klo>=1 else moved_site(l,klo)
    upper=moved_site(u,khi) if khi>=1 else extreme_mean(u,khi,L)
    return lower,upper


def study(a):
    targets={r['target']:int(r['length']) for r in read_records(a.manifest) if r['status']=='included'}
    old=read_graph(a.source,a.source_updates)
    new=read_graph(a.new,a.new_updates)
    if old.keys()!=new.keys():
        raise ValueError('unmatched source and target pairs')
    counts=Counter()
    for r in read_records(a.source):
        t=r['target'];L=targets[t]
        key=t,r['kind'],int(r['a']),int(r['b'])
        low,high=(Fraction(x,10000) for x in scale_interval(L))
        if a.reverse:
            klo,khi=low/2,high/2
        else:
            klo,khi=2/high,2/low
        s=old[key]
        l=Fraction(int(r['lower_num']),int(r['lower_den']))
        u=Fraction(int(r['upper_num']),int(r['upper_den']))
        # Reuse even a threshold proof that did not optimize either endpoint.
        if s=='A': l=max(l,TAU)
        if s=='R': u=min(u,TAU)
        if l>u:raise ValueError(key)
        inherited=('A' if s=='A' and klo>=1 else ('R' if s=='R' and khi<=1 else 'U'))
        lower,upper=interval(l,u,klo,khi,L)
        label='A' if lower>=TAU else ('R' if upper<TAU else inherited)
        if label=='U' and upper==TAU and u==TAU and s=='R':
            # Every transformed upper endpoint is strictly increasing in u.
            label='R'
        if label!='U' and new[key] not in (label,'U'):
            raise ValueError(('incompatible valid decisions',key,label,new[key]))
        counts[r['kind'],inherited,label,new[key]]+=1
    with a.out.open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('pair_type monotone_only mean_interval direct_test count'.split())
        w.writerows([*key,n] for key,n in sorted(counts.items()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','source','new','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--source-updates',nargs='*',type=Path,default=[])
    p.add_argument('--new-updates',nargs='*',type=Path,default=[])
    p.add_argument('--reverse',action='store_true',help='Transfer fixed 2 A to the standard scale.')
    study(p.parse_args())
