"""Independent closest-pair pose replay on PDB decimals and extracted DCD float32 sites."""
import argparse
import csv
import hashlib
import tarfile
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    return [a[(k+1)%3]*b[(k+2)%3]-a[(k+2)%3]*b[(k+1)%3] for k in range(3)]


def action(x,q):
    v,w=q[:3],q[3]
    return [(w*w-dot(v,v))*a+2*dot(v,x)*b-2*w*c for a,b,c in zip(x,v,cross(v,x))]


def source_scale(L):
    # The sign of this integer cubic brackets the protein length scale at 10^-9 Å.
    cells=10**9
    lo,hi=cells//2,20*cells
    target=(124*cells)**3*(L-15)
    while lo+1<hi:
        mid=(lo+hi)//2
        if (100*mid+180*cells)**3<=target:
            lo=mid
        else:
            hi=mid
    return F(lo,cells),F(hi,cells)


def direct_pose(x,y,row):
    q=[int(row[k]) for k in ('qx','qy','qz','qw')]
    t=[F(int(row[k]),10**6) for k in ('tx','ty','tz')]
    d,_=source_scale(len(x))
    norm=dot(q,q)
    scale=10**15
    lower=0
    for a,b in zip(x,y):
        delta=[F(v,norm)+shift-target for v,shift,target in zip(action(a,q),t,b)]
        site=d*d/(d*d+dot(delta,delta))
        lower+=site.numerator*scale//site.denominator
    score=F(lower,scale*len(x))
    assert score>=F(int(row['lower_num']),int(row['lower_den']))
    return score


def direct_rms(x,y,row):
    q=[int(row[k]) for k in ('qx','qy','qz','qw')]
    t=[F(int(row[k]),10**6) for k in ('tx','ty','tz')]
    norm=dot(q,q)
    sse=F(0)
    for a,b in zip(x,y):
        v=[F(u,norm)+shift-target for u,shift,target in zip(action(a,q),t,b)]
        sse+=dot(v,v)
    return sse/len(x)


def canonical_floor(value):
    ticks=value.numerator*10**12//value.denominator
    return f'{ticks//10**12}.{ticks%10**12:012d}'


def verify_group(x,y,floor):
    # Translation minimized by centering: homogeneous unit-quaternion SSE is a
    # symmetric quadratic form. Construct it by polarization on the source PDB.
    x,y=[[[v-sum(row[k] for row in a)/len(a) for k,v in enumerate(r)] for r in a] for a in (x,y)]
    def homogeneous(p):
        norm=dot(p,p)
        return sum((dot(a,a)+dot(b,b))*norm-2*dot(action(a,p),b) for a,b in zip(x,y))
    unit=[[int(i==j) for j in range(4)] for i in range(4)]
    D=[homogeneous(e) for e in unit]
    A=[[D[i]-floor if i==j else
        (homogeneous([u+v for u,v in zip(unit[i],unit[j])])-D[i]-D[j])/2
        for j in range(4)] for i in range(4)]
    # Successive Schur complements, all in rational arithmetic.
    while A:
        pivot=A[0][0]
        assert pivot>0,'failed positive definiteness'
        A=[[A[i][j]-A[i][0]*A[0][j]/pivot for j in range(1,len(A))] for i in range(1,len(A))]


def replay(archive,adk,results):
    with (results/'T1284_closest.csv').open() as stream:
        winner,rival=list(csv.DictReader(stream))
    pairs={}
    for tag in ('T1284_full_closest','T1284_different_model','T1284_sample_comparator'):
        with (results/(tag+'.pairs.csv')).open() as stream:
            pairs[tag]=[r for r in csv.DictReader(stream) if int(r['possible_optimum'])]
    want={row[k] for row in [winner,rival,*sum(pairs.values(),[])] for k in ('model_i','model_j')}
    digest=hashlib.sha256()
    with archive.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''): digest.update(chunk)
    assert digest.hexdigest()=='8538c621368396c6ec9602430290afc5765b1938f1b3ab14f9ce7e3af31a9ab8'
    traces={}
    with tarfile.open(archive,'r|gz') as tar:
        for item in tar:
            if item.name not in want:continue
            lines=tar.extractfile(item).read().splitlines()
            traces[item.name]=[[F(line[k:k+8].strip().decode()) for k in [30,38,46]]
                               for line in lines if line[:6]==b'ATOM  ' and line[12:16].strip()==b'CA']
    assert set(traces)==want and all(len(v)==120 for v in traces.values())
    lower=direct_pose(traces[winner['model_i']],traces[winner['model_j']],winner)
    x,y=traces[rival['model_i']],traces[rival['model_j']]
    floors=[F(a,10**12) for a in (395712709249,494984009601)]
    for k,e in enumerate(floors):
        verify_group(x[k::2],y[k::2],e)
    _,d=source_scale(len(x))
    upper=1-sum(e/(d*d+e) for e in floors)/len(x)
    assert upper<lower
    with (results/'AdK_closest.csv').open() as stream:
        first=next(csv.DictReader(stream))
    with np.load(adk) as source:
        coords=source['coords']
        assert coords.dtype==np.float32
        a,b=[[[F(float(u)) for u in site] for site in coords[int(first[k])]] for k in ['i','j']]
    md_lower=direct_pose(a,b,first)
    print(f'AdK actual pose >= {canonical_floor(md_lower)}')
    for label in ('AdK_full_closest','AdK_final_lag10','AdK_final_lag25'):
        with (results/(label+'.pairs.csv')).open() as stream:
            md_rows=[r for r in csv.DictReader(stream) if int(r['possible_optimum'])]
        assert len(md_rows)==2
        for row in md_rows:
            xx,yy=[[[F(float(v)) for v in site] for site in coords[int(row[k])]] for k in ('i','j')]
            if row['metric']=='TM':
                val=direct_pose(xx,yy,row)
                print(f'{label} actual pose TM >= {canonical_floor(val)}')
            else:
                val=direct_rms(xx,yy,row)
                lo=F(int(row['lower_num']),int(row['lower_den']))
                hi=F(int(row['upper_num']),int(row['upper_den']))
                assert lo<=val<=hi
                verify_group(xx,yy,lo*len(xx))
                print(f'{label} rational-pose mean square and rigid floor verified')
    print(f'T1284 initial sample pose >= {canonical_floor(lower)}; split SSE bound {upper}')
    for tag,rows in pairs.items():
        assert len(rows)==2
        for row in rows:
            x,y=traces[row['model_i']],traces[row['model_j']]
            if row['metric']=='TM':
                val=direct_pose(x,y,row)
                print(f'{tag} actual pose TM >= {canonical_floor(val)}')
            else:
                val=direct_rms(x,y,row)
                lo=F(int(row['lower_num']),int(row['lower_den']))
                hi=F(int(row['upper_num']),int(row['upper_den']))
                assert lo<=val<=hi
                verify_group(x,y,lo*len(x))
                print(f'{tag} rational-pose mean square and rigid floor verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','adk','results'):p.add_argument(name,type=Path)
    a=p.parse_args()
    replay(a.archive,a.adk,a.results)
