"""Prepare same-sequence experimental RNA pools and cut complete-linkage trees."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

from benchmarks.adk_tree_compare import measured_vector
from benchmarks.certificate_audit import scale_interval
from benchmarks.test_split import SEED, rna_scale

OUT = Path('results/long-rna-trees')
PREVIOUS = Path('results/tree-controls')


def write_csv(path, header, rows):
    with path.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def prepare(source, cache, lengths):
    import gemmi
    catalog = json.loads((source/'rna3db-jsons/parse.json').read_text())
    by_sequence = defaultdict(dict)
    for path in sorted((source/'rna3db-mmcifs').glob('*/*/*/*.cif')):
        record = catalog.get(path.stem)
        if record and record['length'] in (1542,2915,3396):
            by_sequence[record['sequence']].setdefault(path.stem[:4],path)
    for length in lengths:
        seq = max((s for s in by_sequence if len(s)==length),key=lambda s: (len(by_sequence[s]),s))
        pool = sorted(by_sequence[seq].values(), key=lambda p:sha256(p.stem.encode()).digest())
        traces, roster = [], []
        common=set(range(1,length+1))
        for path in pool:
            block = gemmi.cif.read_file(str(path)).sole_block()
            assert block.find_value('_entity_poly.pdbx_seq_one_letter_code_can')==seq
            trace = {}
            for atom,site,alt,model,*coords in block.find('_atom_site.',[
                    'label_atom_id','label_seq_id','label_alt_id','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']):
                if gemmi.cif.as_string(atom)!="C3'" or model!='1' or alt not in ('.','A'):
                    continue
                site=int(site)
                if not 1<=site<=length or site in trace:
                    raise ValueError((path,site))
                trace[site]=coords
            proposal=common.intersection(trace)
            if len(trace)*100<95*length or len(proposal)*100<85*length:
                continue
            common=proposal
            traces.append(trace)
            roster.append((path.stem,str(path.relative_to(source)),sha256(path.read_bytes()).hexdigest(),len(trace)))
            if len(traces)==48:
                break
        assert len(traces)>=4
        sites=sorted(common)
        cells=[[[Decimal(v) for v in trace[i]] for i in sites] for trace in traces]
        xyz=np.array(cells,dtype=float)
        grid=np.array([[[int((v*10000).to_integral_value()) for v in point] for point in chain] for chain in cells],dtype=np.int64)
        assert len(set(x.tobytes() for x in xyz))==len(xyz)
        name=f'RNA3DB-{length}'
        np.savez(cache/f'{name}.npz',grid=grid,xyz=xyz)
        write_csv(OUT/f'{name}-models.csv','chain path sha256 observed',roster)
        write_csv(OUT/f'{name}-sites.csv','label_seq_id',[(i,) for i in sites])


def pivot_bounds(grid, target):
    from benchmarks.fractional_quantized import UNIT
    from benchmarks.pivot_distance_cascade import distance_ticks, upper_distance_squared, SCALE
    n,L,_=grid.shape
    i,j=np.triu_indices(n,1)
    centered=grid-grid[:,0:1]
    via=np.full(len(i),SCALE,dtype=np.int64)
    records=[]
    for pivot in np.arange(4)*n//4:
        losses=upper_distance_squared(centered,pivot,scale_interval(L)[0])
        radii=np.array([distance_ticks(v,UNIT*L,True) for v in losses])
        via=np.minimum(via,radii[i]+radii[j])
        records.extend((pivot,k,int(v),UNIT*L,int(radii[k])) for k,v in enumerate(losses))
    write_csv(OUT/f'{target}-references.csv','reference_row row loss_upper_num loss_upper_den distance_upper_1e7',records)
    return via


def cluster(cache,target):
    from benchmarks.fractional_quantized import UNIT
    from benchmarks.threshold_kabsch import compile_exclusion, block_features
    experimental=target.startswith('RNA3DB')
    if experimental:
        with (OUT/f'{target}-models.csv').open() as stream:
            ids=[r['chain'] for r in csv.DictReader(stream)]
    else:
        with Path('results/long-rna-pools/models.csv').open() as stream:
            ids=sorted({int(r['trace_id']) for r in csv.DictReader(stream) if r['target']==target})
    with np.load(cache/f'{target}.npz') as data:
        x,grid=data['xyz'],data['grid']
    n,L,_=x.shape
    assert len(ids)==n
    i,j=np.triu_indices(n,1)
    if experimental:
        starts=[None,*np.linspace(0,L-L//2,4,dtype=int)]
        dist,_=measured_vector(x,i,j,starts,rna_scale(L))
    else:
        with np.load(PREVIOUS/f'{target}.npz') as data:
            dist=data['five']
    z=linkage(dist,method='complete')
    write_csv(OUT/f'{target}-tree.csv','left right distance size',z)
    feature=block_features(grid,np.random.default_rng(SEED).permutation(L))
    exclude=compile_exclusion()
    from benchmarks.pivot_distance_cascade import distance_ticks
    via=pivot_bounds(grid, target)
    summary,assignments=[],[]
    for pct in ((80,95,99) if experimental else (60,70,80)):
        mask=exclude(feature,i,j,scale_interval(L)[1],UNIT*L*(100-pct)//100)
        radius=np.sqrt((100-pct)/100)
        assert np.all(dist[mask]>radius)
        screened=linkage(np.where(mask,1.,dist),method='complete')
        assert np.array_equal(z[z[:,2]<=radius],screened[screened[:,2]<=radius])
        groups=fcluster(z,radius,criterion='distance')
        counts=np.bincount(groups)[1:]
        accepted=via<=distance_ticks(100-pct,100,False)
        assert not np.any(accepted & mask)
        summary.append((target,L,n,pct,len(i),mask.sum(),len(counts),sum(counts==1),counts.max(),sum(counts*(counts-1)//2),accepted.sum(),sum(accepted & (groups[i]==groups[j]))))
        assignments.extend((pct,ids[k],int(g)) for k,g in enumerate(groups))
    write_csv(OUT/f'{target}-cuts.csv','target scored_sites models tau_percent pairs excluded groups singleton_groups largest within_pairs pivot_accepted pivot_accepted_within',summary)
    write_csv(OUT/f'{target}-membership.csv','tau_percent structure group',assignments)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('source',type=Path)
    prep.add_argument('--lengths',nargs='+',type=int,default=[1542,2915,3396])
    run=sub.add_parser('cluster')
    run.add_argument('target')
    for p in (prep,run):
        p.add_argument('cache',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':
        args.cache.mkdir(exist_ok=True,parents=True)
        prepare(args.source,args.cache,args.lengths)
    else:
        cluster(args.cache,args.target)
