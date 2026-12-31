"""Compare co-clustering and ranked retrieval with feasible fixed-correspondence pairs."""
import argparse
import csv
import gzip
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import gemmi
import numpy as np
from riboseek.alphabet import Alphabet, RS80Alphabet
from riboseek.features import pdb_to_features
from riboseek.search import Searcher

from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites

DATA = Path(__file__).resolve().parents[1] / 'results'
COLUMNS = 'target n method seconds build_s total_positive total_rejected total_unknown candidates positive rejected unknown usalign_positive usalign_recovered'.split()


def qtm_edges(binary, paths, folder):
    listing, clusters = folder/'list', folder/'groups'
    for i, path in enumerate(paths):
        (folder/f'{i}.cif').symlink_to(path.resolve())
    listing.write_text(''.join(f'{i}.cif\n' for i in range(len(paths))))
    start = perf_counter()
    subprocess.run([binary, '-dir', str(folder)+'/', listing, '-mol', 'RNA', '-TMcut', '0.8',
                    '-o', clusters], stdout=subprocess.DEVNULL, check=True)
    elapsed = perf_counter()-start
    groups = [[int(x.split('.cif')[0]) for x in line.split()] for line in clusters.read_text().splitlines()]
    assert sorted(i for group in groups for i in group) == list(range(len(paths)))
    return {pair for group in groups for pair in combinations(sorted(group), 2)}, elapsed


def structure_features(path):
    # Some producers omit occupancy or author IDs required by Bio.PDB.
    doc = gemmi.cif.read(str(path))
    block = doc.sole_block()
    atoms = block.get_mmcif_category('_atom_site.', raw=True)
    n = len(atoms['label_seq_id'])
    defaults = {'occupancy': ['1']*n, 'B_iso_or_equiv': ['0']*n,
                'auth_asym_id': atoms['label_asym_id'], 'auth_seq_id': atoms['label_seq_id'],
                'pdbx_PDB_ins_code': ['?']*n}
    missing = {k:v for k,v in defaults.items() if k not in atoms}
    if not missing:
        return pdb_to_features(str(path))
    block.set_mmcif_category('_atom_site.', {**atoms, **missing}, raw=True)
    with tempfile.TemporaryDirectory() as tmp:
        normalized = Path(tmp)/'model.cif'
        doc.write_file(str(normalized))
        return pdb_to_features(str(normalized))


def ribo_edges(paths, check_metadata, budgets=(1,5,10), use_prefilter=True):
    start = perf_counter()
    base = Alphabet.from_pretrained('sa20')
    db = {}
    for i, path in enumerate(paths):
        data = structure_features(path) if check_metadata else pdb_to_features(str(path))
        labels = base.encode(data['features'])
        db[str(i)] = dict(labels=labels, seq=data['sequence'], length=len(labels))
    engine = Searcher(RS80Alphabet.from_pretrained(), db)
    prefilter = use_prefilter and len(paths) > 200
    if prefilter:
        engine.build_index()
    build = perf_counter()-start
    edges = {k: set() for k in budgets}
    for i in range(len(paths)):
        hits = engine.search(str(i), top_n=max(budgets), prefilter=prefilter)
        for rank, h in enumerate(hits,1):
            j = int(h['chain'])
            assert i != j
            for k in budgets:
                if rank <= k:
                    edges[k].add(tuple(sorted((i,j))))
    return edges, build, perf_counter()-start


def compare(target, paths, state, binary, writer, external=None):
    n = len(paths)
    i,j = np.triu_indices(n,1)
    total = [int(np.sum(state[i,j]==k)) for k in (1,-1,0)]

    def report(method, edges, elapsed, build):
        counts = [sum(state[pair]==k for pair in edges) for k in (1,-1,0)]
        independent = ('','') if external is None else (len(external),len(edges & external))
        writer.writerow([target,n,method,elapsed,build,*total,len(edges),*counts,*independent])

    with tempfile.TemporaryDirectory() as scratch:
        edges, elapsed = qtm_edges(binary,paths,Path(scratch))
        report('qTMclust',edges,elapsed,'')
    ranked,build,elapsed = ribo_edges(paths, check_metadata=external is not None)
    for k,edges in ranked.items():
        report(f'RiboSeek@{k}',edges,elapsed,build)


def test42(args, writer):
    models, pairs = defaultdict(list), defaultdict(dict)
    with (DATA/'test42/manifest.csv').open() as f:
        for r in csv.DictReader(f):
            models[r['target']].append(args.cache/(r['sha256']+'.cif'))
    with gzip.open(DATA/'test42/pairs.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['scale']=='rna':
                pairs[r['target']][int(r['i']),int(r['j'])] = (
                    1 if max(float(r['common']),float(r['refined']))>=.8 else -1 if float(r['match'])<.8 else 0)
    external = defaultdict(set)
    with gzip.open(DATA/'test42/usalign_pairs.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if float(r['usalign'])>=.8:
                external[r['target']].add((int(r['i']),int(r['j'])))
    for t,paths in sorted(models.items()):
        ref = np.zeros((len(paths),len(paths)),dtype=np.int8)
        assert len(pairs[t])==len(paths)*(len(paths)-1)//2
        for pair,state in pairs[t].items():
            ref[pair] = state
        compare(t,paths,ref,args.qtm,writer,external[t])


def fixed_states(coords):
    n,length,_ = coords.shape
    d = rna_scale(length)
    poses,features = index(coords,SEED)
    ii,jj = np.triu_indices(n,1)
    ref = np.zeros((n,n),dtype=np.int8)
    for start in range(0,len(ii),256):
        i,j = ii[start:start+256],jj[start:start+256]
        accept = sites(poses[i],poses[j],d).mean(axis=1)>=.8
        ref[i[accept],j[accept]] = 1
        i,j = i[~accept],j[~accept]
        reject = matching(features,i,j,d,length)<.8
        ref[i[reject],j[reject]] = -1
        i,j = i[~reject],j[~reject]
        if len(i):
            x,y = coords[i],coords[j]
            initial = sites(fit(x,y,np.ones((1,length,1))),y,d)
            ok = refinement(x,y,d,initial)>=.8
            ref[i[ok],j[ok]] = 1
    return ref


def large(args,writer):
    with np.load(args.cache/'R2454.npz') as cache:
        ids,coords = cache['model_id'],cache['coords']
    perm = np.random.default_rng(SEED).permutation(len(ids))
    wanted = set(ids[perm[:1000]])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with tarfile.open(args.cache/'R2454.tar.gz','r|gz') as tar:
            for m in tar:
                path = Path(m.name)
                if m.isfile() and path.suffix=='.cif' and path.parent.name=='R2454_all_cifs':
                    ident = int(path.name.split('_')[1])
                    if ident in wanted:
                        (folder/f'{ident}.cif').write_bytes(tar.extractfile(m).read())
        for n in ((1000,) if args.dataset=='R2454-budget' else (100,300,1000)):
            selection = np.sort(perm[:n])
            ref = fixed_states(coords[selection])
            if n==1000:
                assert (np.sum(ref==1),np.sum(ref==-1))==(96,343583)
            paths = [folder/f'{i}.cif' for i in ids[selection]]
            if args.dataset=='R2454-budget':
                for prefilter in (True,False):
                    ranks,build,elapsed = ribo_edges(paths,False,(10,50,100),prefilter)
                    for k,edges in ranks.items():
                        counts = [sum(ref[pair]==c for pair in edges) for c in (1,-1,0)]
                        tag = 'prefilter' if prefilter else 'exhaustive'
                        writer.writerow(['R2454',n,f'RiboSeek-{tag}@{k}',elapsed,build,
                                         96,343583,155821,len(edges),*counts,'',''])
            else:
                compare('R2454',paths,ref,args.qtm,writer)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=['test42','R2454','R2454-budget'])
    for arg in ('cache','qtm','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    with args.output.open('w',buffering=1) as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(COLUMNS)
        (test42 if args.dataset=='test42' else large)(args,writer)
