"""Can a fifth member join the certified R2454 quartet in the full 9,045-model pool?"""
import argparse
import csv
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.fractional_audit import UNIT, edge_lower, rounded_coordinate
from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for
from benchmarks.fractional_source_grids import ARCHIVE_SHA, archived_decimals
from benchmarks.md_r2454_poses import search, witness
from benchmarks.md_top_pairs import box_test
from benchmarks.test_split import SEED, fit, sites


def source_grids(cache,archive,path):
    with np.load(cache) as z:
        ids=z['model_id'].copy()
        coords=z['coords'].astype(float)
    if len(ids)!=9045 or len(set(ids.tolist()))!=len(ids) or coords.shape!=(9045,22,3):
        raise ValueError('Expected the complete R2454 prediction pool')
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z['model_id'],ids)
            if str(z['source_sha256'])!=ARCHIVE_SHA['R2454']:
                raise ValueError('Wrong source archive')
            rigid=z['rigid']
            fine=z['fine']
    else:
        rigid=np.empty(coords.shape,dtype=np.int64)
        fine=np.empty_like(rigid)
        ix={str(n):k for k,n in enumerate(ids)}
        seen=set()
        for name,decimal in archived_decimals('R2454',archive,set(ix)):
            if name in seen:
                raise ValueError('Duplicate original Model_ID')
            seen.add(name)
            k=ix[name]
            np.testing.assert_array_equal(np.asarray(decimal,dtype=float),coords[k])
            for grid,units in ((rigid,300000),(fine,1000000)):
                grid[k]=[[rounded_coordinate(value,units) for value in p] for p in decimal]
        if seen!=set(ix):
            raise ValueError('Missing original model')
        np.savez_compressed(path,model_id=ids,source_sha256=ARCHIVE_SHA['R2454'],rigid=rigid,fine=fine)
    if (np.abs(fine-coords*1e6)>.500001).any() or (np.abs(rigid-coords*300000)>.500001).any():
        raise ValueError('Source grid disagrees with the prediction order')
    # Integral translations preserve the source enclosure as well as T*.
    rigid-=((rigid.min(axis=1)+rigid.max(axis=1))//2)[:,None,:]
    if np.abs(rigid).max()>10**7 or np.abs(fine).max()>10**8:
        raise ValueError('Outside the covered coordinate or squared-distance range')
    return ids,coords,rigid,fine


def internal_lengths(fine,edges):
    result=np.empty((len(fine),len(edges)),dtype=np.int64)
    for k,(i,j) in enumerate(edges):
        delta=fine[:,i]-fine[:,j]
        p=(delta*delta).sum(axis=1)
        roots=np.sqrt(p.astype(float)).astype(np.int64)
        if np.any(roots*roots>p) or np.any((roots+1)*(roots+1)<=p):
            raise ArithmeticError('Unverified integer square root')
        result[:,k]=roots
    return result


def upper_for(a,b,graph):
    cert=graph.fractional(penalties_for(a,b,600000))
    edges=graph.edges[cert.ids]
    degree=np.zeros(22,dtype=int)
    for k in (0,1):
        np.add.at(degree,edges[:,k],cert.twice)
    if (degree>2).any() or not np.isin(cert.twice,(1,2)).all():
        raise ArithmeticError('Invalid fractional certificate')
    short=sum(int(c)*edge_lower(max(0,abs(int(a[k])-int(b[k]))-5),600000)
              for k,c in zip(cert.ids,cert.twice))
    den=44*UNIT
    terms=' '.join(f'{i}-{j}-{c}' for (i,j),c in zip(edges,cert.twice))
    return den-short,den,terms


def run(cache,archive,grid_cache,library,folder):
    ids,coords,grid,fine=source_grids(cache,archive,grid_cache)
    provenance=dict(source_archive_sha256=ARCHIVE_SHA['R2454'],model_count=len(ids),
                    model_id_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                    pose_grid_per_angstrom=1000000,cover_grid_per_angstrom=300000,
                    fine_grid_sha256=hashlib.sha256(fine.astype('<i8').tobytes()).hexdigest(),
                    centered_cover_grid_sha256=hashlib.sha256(grid.astype('<i8').tobytes()).hexdigest())
    (folder/'full_pool_source.json').write_text(json.dumps(provenance,indent=2)+'\n')
    graph=EdgeSet(22,full_edges(22))
    lengths=internal_lengths(fine,graph.edges)
    fn=box_test(library)
    with (folder/'quartet_poses.csv').open() as f:
        model_ids=[int(r['archive_id']) for r in csv.DictReader(f)]
    by_id={int(name):k for k,name in enumerate(ids)}
    quartet=np.array([by_id[name] for name in model_ids],dtype=int)
    # Four feasible scores only choose the order in which to try upper bounds.
    poses=fit(coords,coords[quartet[0]:quartet[0]+1],np.ones((1,22,1)))
    ranks=np.argsort(np.array([sites(poses,poses[k],.6).mean(axis=1) for k in quartet]),axis=0).T
    triple=np.array(list(combinations(range(22),3)))
    initial=np.zeros((len(triple)+1,22))
    initial[np.arange(len(triple))[:,None],triple]=1
    initial[-1]=1
    first_path=folder/'full_pool_fractional.csv.gz'
    with gzip.open(first_path,'wt') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('model','failed_against','upper_num','upper_den','edge_terms'))
        needs=[]
        for i in range(len(ids)):
            if i in quartet:
                continue
            for j in quartet[ranks[i]]:
                num,den,terms=upper_for(lengths[i],lengths[j],graph)
                if 5*num<4*den:
                    w.writerow((ids[i],ids[j],num,den,terms))
                    break
            else:
                needs.append(i)
    print('Full database, excluded by a fractional upper bound, still possible:',
          len(ids),len(ids)-4-len(needs),len(needs),flush=True)
    with (folder/'full_pool_pose_trials.csv').open('w') as poseout, (folder/'full_pool_cover.csv').open('w') as coverout, (folder/'full_pool_extensions.csv').open('w') as res:
        pw=csv.writer(poseout,lineterminator='\n')
        cw=csv.writer(coverout,lineterminator='\n')
        rw=csv.writer(res,lineterminator='\n')
        pw.writerow(('model','member','attained_float','accepted','lower_num','lower_den',
                     'qx','qy','qz','qw','tx','ty','tz','translation_den'))
        cw.writerow(('model','member','nodes','depth','mode','rejected','rotation_nodes','translation_boxes'))
        rw.writerow(('model','outcome','failed_against'))
        for i in needs:
            pending=[]
            for j in quartet[ranks[i]]:
                rng=np.random.default_rng([SEED,int(ids[i]),int(ids[j])])
                score,rot,tr=search(coords[i],coords[j],initial,rng.choice(len(triple),24,replace=False))
                num,den,q,t=witness(fine[i],fine[j],rot,tr)
                yes=(5*num>=4*den)
                pw.writerow((ids[i],ids[j],score,int(yes),num,den,*q,*t,10**6))
                if not yes:
                    pending.append((score,int(j)))
            if not pending:
                rw.writerow((ids[i],'extends',''))
            else:
                rejected=None
                for cap,depth,mode in ((2000,6,1),(20000,8,1),(200000,14,1),(1000000,17,3)):
                    for _,j in sorted(pending):
                        stats=np.zeros(4,dtype=np.int64)
                        verdict=fn(grid[i],grid[j],22,180000,cap,depth,stats,4,5,mode)
                        if verdict not in (0,1):
                            raise ArithmeticError('Invalid rigid cover result')
                        cw.writerow((ids[i],ids[j],cap,depth,mode,verdict,*stats[:2]))
                        if verdict:
                            rejected=j
                            break
                    if rejected is not None:
                        break
                rw.writerow((ids[i],'excluded' if rejected is not None else 'open',
                             ids[rejected] if rejected is not None else ''))
            for file in (poseout,coverout,res):
                file.flush()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['cache','archive','grid_cache','library','folder']:
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    run(args.cache,args.archive,args.grid_cache,args.library,args.folder)
