"""Rebuild all counts from the unrounded query and panel ledgers."""
from bisect import bisect_left
import csv
from itertools import combinations
from math import comb, isqrt
from pathlib import Path
import sys

UNIT = 10**10
P = '1ehz_A'


def radius(ticks):
    """Round sqrt(1-S) upwards, with S already rounded down."""
    z = (UNIT-ticks)*UNIT
    return isqrt(z-1)+1 if z else 0


def proves(a,b,cut):
    if (radius(a)+radius(b))**2 <= (UNIT-cut)*UNIT:
        return True
    # If outward rounding lost equality, compare the radical sum exactly.
    x,y=UNIT-a,UNIT-b
    z=UNIT-cut-x-y
    return z>=0 and z*z>=4*x*y


def through_pool(values, cut):
    v=sorted(values,reverse=True)
    j=len(v)-1
    pairs=0
    for i,a in enumerate(v):
        while i<j and not proves(a,v[j],cut):
            j-=1
        if i>=j:
            break
        pairs+=j-i
    return pairs


def summarize(dest):
    with (dest/'lengths.csv').open() as stream:
        lengths={r['chain']:int(r['observed']) for r in csv.DictReader(stream)}
    assert len(lengths)==15441
    lengths={k:n for k,n in lengths.items() if n>0}
    panel=(dest/'panel.txt').read_text().splitlines()
    assert len(set(k[:4] for k in panel))==len(panel)==96 and panel[0]==P
    with (dest/'scores.csv').open() as stream:
        data=list(csv.DictReader(stream))
    rows={(r['x'],r['y']):r for r in data}
    assert len(rows)==len(data)
    query=[(P,k) for k,l in lengths.items() if k!=P and min(l,76)*5>=max(l,76)*3]
    subset=list(combinations(panel,2))
    assert set(rows)==set(query)|set(subset)
    lens=sorted(lengths.values())
    entries=[]
    implied=[]
    for t in (6,7,8):
        cut=t*UNIT//10
        all_excluded=sum(bisect_left(lens,(l*t+9)//10) for l in lens)
        for method in ('ordered','free'):
            def score(k):
                # Every ordered alignment is also a feasible unrestricted one.
                v=int(rows[k][method+'_ticks'])
                return max(v,int(rows[k]['ordered_ticks'])) if method=='free' else v
            def hit(k):
                return score(k)>=cut
            def reach(k,col):
                return float(rows[k][method+'_'+col])>=t/10
            def via(x,y):
                return proves(score((P,x)),score((P,y)),cut)
            for name,keys,total in [('query',query,len(lens)-1),('panel',subset,len(subset))]:
                eligible=[k for k in keys if 10*min(map(lengths.get,k))>=t*max(map(lengths.get,k))]
                assert sum(hit(k) for k in eligible)==sum(hit(k) for k in keys)
                raw=sum(reach(k,'final') for k in eligible)
                assert raw==sum(int(rows[k][method+'_ticks'])>=cut for k in eligible)
                direct=sum(hit(k) for k in eligible)
                frozen=sum(reach(k,'frozen') for k in eligible)
                extra=sum(reach(k,'final') and not reach(k,'frozen') for k in eligible)
                missed=frozen+extra-raw
                others=[(x,y) for x,y in eligible if x!=P and via(x,y)]
                nnew=sum(not hit(k) for k in others)
                entries.append([name,method,t/10,total,total-len(eligible),
                                sum(reach(k,'initial') for k in eligible),frozen,raw,
                                extra,missed,direct,len(others),nnew,len(eligible)-direct-nnew])
            via_all=through_pool([score(k) for k in query],cut)
            neighbours=[y for x,y in query if hit((x,y))]
            if method=='ordered':
                passed=[(t/10,x,y) for x,y in combinations(neighbours,2) if via(x,y)]
                assert len(passed)==via_all
                implied.extend(passed)
            direct=sum(hit(k) for k in query)
            total=comb(len(lens),2)
            entries.append(['all_via_query',method,t/10,total,all_excluded,
                            '','','','','',direct,via_all,via_all,total-all_excluded-direct-via_all])
    with (dest/'via_1ehz.csv').open('w') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['tau','x','y'])
        w.writerows(implied)
    with (dest/'counts.csv').open('w') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow('pool rule tau pairs excluded initial frozen alternating gained lost direct via new_via open'.split())
        w.writerows(entries)


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
