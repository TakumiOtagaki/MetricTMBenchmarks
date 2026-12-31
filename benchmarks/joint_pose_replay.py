"""Re-evaluate placements on original CIF decimals by quaternion vector products."""
import argparse
import csv
import hashlib
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from benchmarks.certificate_audit import scale_interval
from benchmarks.cif_trace import read_trace
from benchmarks.fractional_pilot import groups


def cross(a,b):
    return [a[(k+1)%3]*b[(k+2)%3]-a[(k+2)%3]*b[(k+1)%3] for k in range(3)]


def apply(x,q,t):
    # Row-vector application of the rotation matrix = its inverse rotation on columns.
    v=[-z for z in q[:3]]
    n=sum(z*z for z in q)
    c=cross(v,x);cc=cross(v,c)
    return [x[k]+2*(q[3]*c[k]+cc[k])/n+t[k] for k in range(3)]


def source_replay(a):
    with a.poses.open() as f: rows=list(csv.DictReader(f))
    poses=defaultdict(dict);manifest=groups()
    for r in rows:
        t=r['target'];i=int(r['model'])
        if manifest[t][i]['sha256']!=r['sha256'] or i in poses[t]:raise ValueError('wrong manifest')
        raw=(a.cache/(r['sha256']+'.cif')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('corrupt input')
        seq=''.join((a.fasta/(t+'.fasta')).read_text().splitlines()[1:])
        _,dec,_=read_trace(raw,seq)
        q=[int(r['q'+k]) for k in 'xyzw'];tr=[Fraction(int(r['t'+k]),10000) for k in 'xyz']
        poses[t][i]=[apply([Fraction(v) for v in p],q,tr) for p in dec]
    with a.scores.open() as f:
        roster={(r['target'],int(r['i']),int(r['j'])):Fraction(int(r['num']),int(r['den'])) for r in csv.DictReader(f)}
    counted=0
    with a.output.open('x') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('target i j verified_score_rounded_down numerator denominator'.split())
        for t,members in sorted(poses.items()):
            for i,j in combinations(sorted(members),2):
                x,y=members[i],members[j]
                d=Fraction(scale_interval(len(x))[0],10000)
                unit=10**14
                total=0
                for xi,yi in zip(x,y):
                    value=d*d/(d*d+sum((a-b)**2 for a,b in zip(xi,yi)))
                    total+=int(unit*value)
                den=len(x)*unit
                val=Fraction(total,den)
                if val<roster[t,i,j] or 5*total<4*den:raise ValueError((t,i,j,'witness did not replay'))
                out.writerow([t,i,j,f'{(total*10**12//den)/10**12:.12f}',total,den]);counted+=1
    if counted!=len(roster):raise ValueError('incomplete replay')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','fasta','poses','scores','output'):p.add_argument(key,type=Path)
    source_replay(p.parse_args())
