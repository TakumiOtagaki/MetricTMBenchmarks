"""First-stage online join with matched compiled pair kernels; see shard_search."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.adaptive_shards import AdaptiveChoice
from benchmarks.ensemble_scaling import rna_scale
from benchmarks.shard_search import ShardIndex
from benchmarks.test_split import SEED
from metrictm import fit, matching_features


def replay(stream, d, tau, mode, capacity, buffer, output_ids=False):
    start=perf_counter()
    n,L=stream.shape[:2]
    rng=np.random.default_rng(SEED)
    edges=np.stack([rng.permutation(L)[:2*(L//2)].reshape(-1,2) for _ in range(8)])
    poses=np.empty_like(stream)
    features=np.empty((n,*edges.shape[:2]))
    if mode=='adaptive':
        idx=AdaptiveChoice(features,poses,d,tau,capacity,buffer)
    else:
        idx=ShardIndex(features,poses,d,tau,mode,capacity,buffer)
    totals=np.zeros(7,dtype=int)
    digest=hashlib.sha256()
    id_digest=hashlib.sha256() if output_ids else None
    prep=insert=output=0.
    output_count=0
    prefixes={}
    id_prefixes={}
    times=[]
    peak_index=0
    for i,model in enumerate(stream):
        tick=perf_counter()
        poses[i]=fit(model,stream[0])
        features[i]=matching_features(model,edges)
        ready=perf_counter()
        prep+=ready-tick
        counts,sums,labels=idx.query(poses[i],features[i],return_labels=output_ids)
        query_done=perf_counter()
        if output_ids:
            # Consume the explicit accepted and undecided IDs per query. The
            # caller may stream these arrays without storing all earlier pairs.
            hits=np.flatnonzero(labels == 1)
            unresolved=np.flatnonzero(labels == 2)
            if len(hits)!=counts[0] or len(unresolved)!=counts[1]:
                raise ArithmeticError('explicit IDs disagree with aggregate counts')
            output_count+=len(hits)+len(unresolved)
            id_digest.update(counts[:2].astype('<i8',copy=False).tobytes())
            id_digest.update(hits.astype('<i8',copy=False).tobytes())
            id_digest.update(unresolved.astype('<i8',copy=False).tobytes())
        totals+=counts
        digest.update(counts[:2].astype('<i8',copy=False).tobytes())
        digest.update(sums.astype('<u8',copy=False).tobytes())
        if i+1 in (3000,8000):
            prefixes[i+1]=digest.hexdigest()
            if output_ids:
                id_prefixes[i+1]=id_digest.hexdigest()
        done=perf_counter()
        times.append(query_done-ready)
        output+=done-query_done
        idx.insert(i)
        insert+=perf_counter()-done
        if (i+1)%buffer==0:
            peak_index=max(peak_index,sum(shard.nbytes() for shard in idx.shards))
    total=perf_counter()-start
    a,u,tested,visited,b_rej,m_acc,p_acc=map(int,totals)
    possible=n*(n-1)//2
    if tested+b_rej+m_acc+p_acc!=possible:
        raise ArithmeticError('node and leaf counts do not partition the join')
    return dict(total_s=total,feature_s=prep,query_s=sum(times),insert_s=insert,
                output_s=output,output_format='explicit-ids' if output_ids else 'aggregates',
                output_id_count=output_count,feature_pose_bytes=features.nbytes+poses.nbytes,
                tag_id_bytes=idx.tags.nbytes+idx.ids.nbytes,
                p50_ms=1000*np.quantile(times,.50),p95_ms=1000*np.quantile(times,.95),
                p99_ms=1000*np.quantile(times,.99),pairs=possible,accepted=a,unresolved=u,
                rejected=possible-a-u,pair_tests=tested,node_tests=visited,
                bulk_reject=b_rej,bulk_metric_accept=m_acc,bulk_profile_accept=p_acc,
                peak_tree_array_bytes=peak_index,sha256=digest.hexdigest(),
                id_sha256=id_digest.hexdigest() if output_ids else '',
                prefix_sha256=json.dumps(prefixes,separators=(',',':')),
                prefix_id_sha256=json.dumps(id_prefixes,separators=(',',':')) if output_ids else '',
                probe_queries=idx.probe_queries if mode=='adaptive' else 0,
                primary_box_queries=idx.primary_box_queries if mode=='adaptive' else 0,
                probe_events=json.dumps(idx.events,separators=(',',':')) if mode=='adaptive' else '')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--sizes',type=int,nargs='+',default=[1000])
    p.add_argument('--tau',type=float,nargs='+',default=[.8])
    p.add_argument('--modes',nargs='+',choices=ShardIndex.MODES+('adaptive',),default=['scan','flat-box','box','box-metric','hybrid'])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--orders',type=int,default=1)
    p.add_argument('--seed-offset',type=int,default=0,help='start at the specified offset from the first seed')
    p.add_argument('--order',choices=['random','file'],default='random')
    p.add_argument('--capacity',type=int,default=16)
    p.add_argument('--buffer',type=int,default=128)
    p.add_argument('--output-ids',action='store_true',
                   help='consume per-query accepted and undecided ID arrays')
    p.add_argument('--protein',nargs='*',default=['T1284','adk_dims'])
    args=p.parse_args()
    if args.order=='file' and (args.orders!=1 or args.seed_offset):
        p.error('file order has no independent random seeds')
    # Warm both compiled traversal kernels before the stopwatch starts.
    warm=np.random.default_rng(7).normal(size=(8,5,3))
    replay(warm,1.,.8,'hybrid',2,4)
    with args.output.open('x') as stream:
        writer=None
        for path in args.inputs:
            with np.load(path) as arc:
                coords=np.ascontiguousarray(arc['coords'],dtype=np.float64)
            if not np.isfinite(coords).all():
                raise ValueError('nonfinite coordinates')
            L=coords.shape[1]
            d=max(.5,1.24*np.cbrt(L-15)-1.8) if path.stem in args.protein else rna_scale(L)
            for n in args.sizes:
                if n>len(coords): raise ValueError(f'{path}: insufficient sample for {n}')
                for o in range(args.seed_offset,args.seed_offset+args.orders):
                    ix=(np.random.default_rng(SEED+o).permutation(len(coords))[:n]
                        if args.order=='random' else np.linspace(0,len(coords)-1,n,dtype=int))
                    sample=coords[ix]
                    for tau in args.tau:
                        expected=None
                        expected_ids=None
                        for rep in range(args.repeats):
                            shift=(rep+o)%len(args.modes)
                            for mode in args.modes[shift:]+args.modes[:shift]:
                                result=replay(sample,d,tau,mode,args.capacity,args.buffer,args.output_ids)
                                if expected is None: expected=result['sha256']
                                if expected_ids is None: expected_ids=result['id_sha256']
                                if result['id_sha256']!=expected_ids:
                                    raise ArithmeticError('explicit ID stream mismatch')
                                if result['sha256']!=expected:
                                    raise ArithmeticError(f'label fingerprint mismatch: {path.stem} {n} {mode}')
                                row=dict(target=path.stem,n=n,length=L,d=d,tau=tau,order=args.order,
                                         seed=SEED+o,rep=rep,capacity=args.capacity,buffer=args.buffer,
                                         mode=mode,**result)
                                if writer is None:
                                    writer=csv.DictWriter(stream,row,lineterminator='\n')
                                    writer.writeheader()
                                writer.writerow(row)
                                stream.flush()


if __name__=='__main__':
    main()
