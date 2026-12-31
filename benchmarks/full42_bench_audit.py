"""Cross-check experimental hit IDs against independent integer certificates."""
import csv
import gzip
import sys
import numpy as np


def read(path,truth):
    out = {}
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f):
            t = r['target']
            i,j = int(r['i']),int(r['j'])
            if t not in out:
                out[t] = np.zeros((152,152),dtype=np.uint8)
            assert 0<=i<j<152 and not out[t][i,j]
            if truth:
                value = {'A':1,'R':2,'U':3}[r['decision']]
            else:
                direct,screen = int(r['direct']),int(r['screen'])
                us = float(r['us_score'])>=.8
                assert (screen>0)==(direct>0) and not (us and direct<=0)
                value = 1 if us else 2 if direct>0 else 3 if screen<0 else 4
            out[t][i,j] = value
    assert len(out)==42 and all(np.count_nonzero(a)==11476 for a in out.values())
    return out


def audit(scores,ledger):
    got = read(scores,False)
    true = read(ledger,True)
    table = np.zeros((5,4),dtype=int)
    for t,a in got.items():
        np.add.at(table,(a,true[t]),1)
    assert table[1:,1:].sum()==481992
    assert not table[1:3,2].any() and table[3,1]==0
    print('search,certified_hit,certified_excluded,open')
    for label,row in zip(('US_and_both_RK','both_RK_only','excluded','open'),table[1:,1:]):
        print(label,*row,sep=',')


if __name__=='__main__':
    audit(*sys.argv[1:])
