"""Rigid-cover attempts for the certified 1,000-prediction CASP17 R2454 roster."""
import argparse
import csv
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_top_pairs import box_test
from benchmarks.fractional_audit import rounded_coordinate
from benchmarks.fractional_source_grids import archived_decimals, ARCHIVE_SHA
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import SEED


MANIFEST = Path('results/extended_study/fractional/R2454_roster.csv')
LABELS = Path('results/extended_study/fractional/R2454_strong_labels.npz')
ROSTER = Path('results/extended_study/fractional/R2454_strong_open.csv.gz')
RIGID_GRID_SHA = '2b8f2bfee0d29cabd36fb1746aed54986a65d9e560a47c70ef90cde0471b2d13'


def inputs(grid_path, cache_path, outdir):
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    index = np.array([int(r['cache_index']) for r in rows])
    model = np.array([int(r['archive_identifier']) for r in rows])
    np.testing.assert_array_equal([int(r['local_index']) for r in rows], np.arange(1000))
    np.testing.assert_array_equal(index, np.sort(np.random.default_rng(SEED).permutation(9045)[:1000]))
    with np.load(cache_path) as archive:
        np.testing.assert_array_equal(archive['model_id'][index],model)
        coords = archive['coords'][index]
    with np.load(grid_path) as z:
        grid=np.ascontiguousarray(z['coarse'],dtype=np.int64)
        fine=np.ascontiguousarray(z['fine'],dtype=np.int64)
    if grid.shape!=(1000,22,3) or fine.shape!=grid.shape or coords.shape!=grid.shape:
        raise ValueError('The array must contain 1,000 complete 22-residue traces')
    if (np.abs(grid-coords*10000)>.500001).any() or (np.abs(fine-coords*10**6)>.50001).any():
        raise ArithmeticError('Source rounding and model order do not match the archive cache')
    i,j=np.triu_indices(1000,1)
    with np.load(LABELS) as z:
        labels=z['R2454']
    if len(labels)!=499500 or list(np.bincount(labels.astype(int)+1,minlength=3))!=[493496,5908,96]:
        raise ValueError('Unexpected initial certified pool')
    gaps = list(zip(i[labels==0].tolist(),j[labels==0].tolist()))
    with gzip.open(ROSTER,'rt') as f:
        declared=[(int(r['i']),int(r['j'])) for r in csv.DictReader(f)]
    if len(set(declared))!=len(gaps) or set(declared)!=set(gaps):
        raise ValueError('Residual file does not match the certified label array')
    outdir.mkdir(parents=True,exist_ok=True)
    data=dict(pool_size=1000,source_pool=9045,residues=22,d_angstrom='3/5',
              coarse_units_per_angstrom=10000, source_atom="C3'",
              original_archive_sha256=ARCHIVE_SHA['R2454'],
              rigid_grid_units_per_angstrom=300000,
              rigid_grid_contiguous_le_i8_sha256=RIGID_GRID_SHA,
              cache_order_seed=SEED, label_array_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
              coordinates_sha256=hashlib.sha256(np.ascontiguousarray(coords,dtype='<f8')).hexdigest(),
              integer_grid_sha256=hashlib.sha256(grid.astype('<i8',copy=False)).hexdigest(),
              manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    (outdir/'source.json').write_text(json.dumps(data,indent=2)+'\n')
    return model,grid,fine,gaps,list(zip(i[labels==1].tolist(),j[labels==1].tolist()))


def precision_grid(archive, model_ids, units, destination):
    if units not in (100000, 300000):
        raise ValueError('Unsupported upper precision')
    if destination.exists():
        with np.load(destination) as existing:
            np.testing.assert_array_equal(existing['model_id'], model_ids)
            if int(existing['units']) != units or str(existing['source_sha256']) != ARCHIVE_SHA['R2454']:
                raise ValueError('Precision grid cache disagrees with source')
            grid=np.ascontiguousarray(existing['grid'],dtype=np.int64)
            if (units==300000 and hashlib.sha256(grid.astype('<i8').tobytes()).hexdigest()!=
                    RIGID_GRID_SHA):
                raise ArithmeticError('Precision-grid checksum mismatch')
            return grid
    if archive is None:
        raise ValueError('Need original source archive to produce a new precision grid')
    mapping={int(k):i for i,k in enumerate(model_ids)}
    grid=np.empty((1000,22,3),dtype=np.int64)
    seen=set()
    for key,dec in archived_decimals('R2454',archive,{str(k) for k in mapping}):
        k=int(key)
        if k in seen:
            raise ValueError('Duplicate model ID')
        seen.add(k)
        grid[mapping[k]]=[[rounded_coordinate(z,units) for z in site] for site in dec]
    if seen != set(mapping):
        raise ValueError('Missing source models')
    if np.max(np.abs(grid))>10000000:
        raise ValueError('Model outside integer cover domain')
    np.savez_compressed(destination,grid=grid,units=units,model_id=model_ids,
                        source_sha256=ARCHIVE_SHA['R2454'])
    return grid


def run(args):
    if args.curvature and args.variant not in ('contract','weighted_contract'):
        raise ValueError('Curvature requires a contracted Taylor cover')
    model,grid,_,gaps,positives=inputs(args.grid,args.cache,args.output.parent)
    if args.units!=10000:
        if args.grid_cache is None:
            raise ValueError('Specify --grid-cache for a finer source grid')
        grid=precision_grid(args.cif_archive,model,args.units,args.grid_cache)
    scale=3*args.units//5
    if args.positive_controls:
        gaps=positives
    if args.only:
        with args.only.open() as f:
            selected={(int(r['i']),int(r['j'])) for r in csv.DictReader(f)}
        if not selected<=set(gaps):
            raise ValueError('Selected targets are not in the certified input roster')
        gaps=[pair for pair in gaps if pair in selected]
    excluded=set()
    for path in args.prior or []:
        with path.open() as f:
            excluded.update((int(r['i']),int(r['j'])) for r in csv.DictReader(f) if int(r['rejected']))
    gaps=[p for p in gaps if p not in excluded]
    weights = {}
    if args.poses:
        with gzip.open(args.poses,'rt') as f:
            for r in csv.DictReader(f):
                pair=int(r['i']),int(r['j'])
                if int(r['accepted']):
                    excluded.add(pair)
                elif args.variant in ('combined','weighted_contract'):
                    w=np.fromstring(r['site_weights'],sep=' ',dtype=np.int64)
                    if w.shape!=(22,) or (w<0).any() or (w>1024).any():
                        raise ValueError('Invalid site weights')
                    weights[pair]=w
        gaps=[p for p in gaps if p not in excluded]
    if args.sample and args.sample<len(gaps):
        ids=np.random.default_rng(SEED).choice(len(gaps),args.sample,replace=False)
        gaps=[gaps[k] for k in sorted(ids)]
    if args.variant in ('local','contract'):
        fn=box_test(args.library)
    else:
        dll=ctypes.CDLL(str(args.library.resolve()))
        fn={'combined':dll.rigid_reject_combined,'taylor':dll.rigid_reject_taylor}.get(args.variant)
        if args.variant=='weighted_contract':
            fn=dll.rigid_reject_weighted_at
        ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr]
        if args.variant=='weighted_contract':
            fn.argtypes=fn.argtypes+[ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
        elif args.variant=='combined':
            fn.argtypes=fn.argtypes+[ptr,ctypes.c_int64]
        fn.restype=ctypes.c_int
    with args.output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('i','j','archive_i','archive_j','node_cap','translation_depth','local','variant','units_per_A','swapped','curvature',
                    'rejected','rotations','translations','empty','deepest','seconds'))
        for k,(i,j) in enumerate(gaps):
            stats=np.zeros(4,dtype=np.int64)
            t=perf_counter()
            fixed = args.variant in ('local','contract')
            contract_mode = 4 if args.curvature else 3
            local_mode = contract_mode if args.variant=='contract' else int(args.local)
            extra=(4,5,local_mode) if fixed else ()
            if args.variant in ('combined','weighted_contract'):
                residue_weights=weights[i,j]
                least_squares=min(2**62,weighted_floor(grid[i],grid[j],residue_weights))
                prefix=(4,5,contract_mode) if args.variant=='weighted_contract' else ()
                extra=(*prefix,residue_weights,least_squares)
            x,y=(grid[j],grid[i]) if args.swap else (grid[i],grid[j])
            status=fn(x,y,22,scale,args.nodes,args.depth,stats,*extra)
            if status not in (0,1) or (args.positive_controls and status==1):
                raise ArithmeticError('Unexpected rigid cover result')
            w.writerow((i,j,model[i],model[j],args.nodes,args.depth,int(args.local),args.variant,args.units,int(args.swap),int(args.curvature),status,
                        *stats,perf_counter()-t))
            if args.nodes>=200000 or k%50==0:
                f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('grid','cache','library','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--nodes',type=int,default=2000)
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--sample',type=int)
    p.add_argument('--only',type=Path,help='Restrict to named local i,j pairs')
    p.add_argument('--positive-controls',action='store_true')
    p.add_argument('--simple',dest='local',action='store_false')
    p.add_argument('--prior',nargs='*',type=Path)
    p.add_argument('--poses',type=Path)
    p.add_argument('--units',type=int,default=10000)
    p.add_argument('--grid-cache',type=Path)
    p.add_argument('--cif-archive',type=Path)
    p.add_argument('--curvature',action='store_true',help='Use the radius-dependent Taylor Hessian bound')
    p.add_argument('--swap',action='store_true',help='Exchange query and target to change the cover geometry')
    p.add_argument('--variant',choices=['local','combined','taylor','contract','weighted_contract'],default='local')
    run(p.parse_args())
