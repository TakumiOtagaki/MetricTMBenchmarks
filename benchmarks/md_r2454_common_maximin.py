"""Find and replay a simultaneous arrangement for every largest R2454 group."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from benchmarks.md_common_quartet import placement
from benchmarks.md_r2454_group_replay import pose_record
from benchmarks.md_verify_quartet import place,score


def optimize(source,output,members):
    with np.load(source) as z:
        ids=list(z['model_id']);raw=z['raw_decimal'];units=z['raw_unit']
    raw_points=[]
    for a in members:
        i=ids.index(a)
        raw_points.append([[Fraction(int(c),int(units[i])) for c in row] for row in raw[i]])
    coords=np.asarray(raw_points,dtype=float)
    best_score=-1;best=None
    for offset in range(len(members)):
        idxs=np.roll(np.arange(len(members)),offset)
        _,r,t,_,s=placement(coords[idxs])
        if s.min()>best_score:
            best_score=s.min();best={int(i):pose_record(rot,shift) for i,rot,shift in zip(idxs,r,t)}
    fields=['qx','qy','qz','qw','tx','ty','tz','translation_den']
    with (output/'optimized_common_poses.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['archive_id',*fields])
        for i,a in enumerate(members):w.writerow([a,*[best[i][c] for c in fields]])
    placements=[place(best[i],xyz) for i,xyz in enumerate(raw_points)]
    centroid=sum(placements)/len(placements);bounds=[]
    with (output/'optimized_common_scores.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['archive_i','archive_j','score_floor','denominator'])
        for i,j in combinations(range(len(members)),2):
            val=score(placements[i],placements[j]);floor=int(val*10**12);bounds.append(floor)
            w.writerow([members[i],members[j],floor,10**12])
        for i,a in enumerate(members):w.writerow([a,'mean',int(score(placements[i],centroid)*10**12),10**12])
    meta={'members':members,'min_common_floor12':min(bounds),'ordered_starts':len(members)}
    (output/'optimized_common.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('folder',type=Path);p.add_argument('--group',action='append',required=True)
    a=p.parse_args()
    for group in a.group:
        sub=a.folder/group
        if (sub/'members.json').exists():members=json.loads((sub/'members.json').read_text())['members']
        else:
            members=json.loads((a.folder/f'{group}.json').read_text())['group_witness']
            sub.mkdir(exist_ok=True);(sub/'members.json').write_text(json.dumps({'members':members})+'\n')
        optimize(a.source,sub,members)
