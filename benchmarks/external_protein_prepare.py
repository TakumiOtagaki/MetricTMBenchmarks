"""Read protein C-alpha traces for four RNA-bound protein systems from Level 3."""
import argparse
import csv
import hashlib
import tarfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import gemmi
import numpy as np

from benchmarks.casp16_consensus_controls import proper_key


TARGETS=('1AUD','1EKZ','1RGO','2L5D')
RELEASE_MD5='fc9f5c9c11beaf0511547471de9654f0'
TOKENS=('label_asym_id','label_seq_id','label_comp_id','label_atom_id','label_alt_id',
        'Cartn_x','Cartn_y','Cartn_z','pdbx_PDB_model_num')


def inspect_model(payload,sequence):
    block=gemmi.cif.read_string(payload.decode()).sole_block()
    chains=defaultdict(dict)
    for c,k,aa,atom,alt,x,y,z,n in block.find('_atom_site.',TOKENS):
        if gemmi.cif.as_string(atom)!='CA' or k in ('.','?'):continue
        key=(int(n),c)
        if alt not in ('.','?') or int(k) in chains[key]:raise ValueError('alternate C-alpha site')
        letter=gemmi.find_tabulated_residue(aa).one_letter_code
        chains[key][int(k)]=(letter,(x,y,z))
    rows=[]
    for n in sorted({i for i,c in chains}):
        selected=[(c,site) for (m,c),site in chains.items() if m==n and
                  set(site)==set(range(1,len(sequence)+1)) and
                  ''.join(site[i][0] for i in sorted(site))==sequence]
        if len(selected)!=1:raise ValueError(f'model {n}: {len(selected)} exact full-sequence protein chains')
        c,site=selected[0]
        coords=np.array([[Decimal(v) for v in site[i][1]] for i in sorted(site)],dtype=object)
        if any(abs(v)>500 or v.as_tuple().exponent < -20 for v in coords.ravel()):
            raise ValueError('source precision/extent outside declared range')
        rows.append((n,c,coords))
    if not rows:raise ValueError('no complete protein chain')
    return rows


def run(src,scratch,manifest):
    scratch.mkdir(parents=True,exist_ok=True)
    seq={t:''.join(l for l in (src/'RNA3D_decoys/level3/fasta/protein'/(t+'_protein.fasta')).read_text().splitlines() if not l.startswith('>')) for t in TARGETS}
    archive=src/'level3.tar.gz'
    digest=hashlib.md5()
    with archive.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):digest.update(buf)
    if digest.hexdigest()!=RELEASE_MD5:raise ValueError('Level 3 release MD5 mismatch')
    wanted={f'RNA3D_decoys/level3/native/{t}.cif':(t,'nmr','deposited') for t in TARGETS}
    with (src/'level3.models.tsv').open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            if r['target_id'] in TARGETS:
                name=r['decoy_member']
                if name in wanted:raise ValueError('duplicate roster identifier')
                wanted[name]=(r['target_id'],'predictions',r['method'])
    samples=defaultdict(list);seen=set()
    with tarfile.open(archive,'r|gz') as stream:
        for e in stream:
            if e.name not in wanted or not e.isfile():continue
            if e.name in seen:raise ValueError('duplicate archive entry')
            seen.add(e.name);t,kind,method=wanted[e.name]
            raw=stream.extractfile(e).read()
            for model,chain,coords in inspect_model(raw,seq[t]):
                ident=f'{e.name}#model={model}'
                samples[t,kind].append((ident,method,model,chain,hashlib.sha256(raw).hexdigest(),coords))
    if seen!=wanted.keys():raise ValueError('source archive and manifest differ')
    with manifest.open('x') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow('target pool local_index identifier method model chain source_sha256 sites geometry_class'.split())
        for (t,kind),pool in sorted(samples.items()):
            pool.sort(key=lambda r:(r[0].split('#')[0],r[2]))
            equivalence={};ids=[];names=[];x=[];coarse=[];fine=[];decimals=[]
            for i,(ident,method,model,chain,sha,coords) in enumerate(pool):
                exact=np.array([[int(v*10**20) for v in row] for row in coords],dtype=object)
                key=proper_key(exact)
                label=equivalence.setdefault(key,len(equivalence))
                ids.append(label);names.append(ident)
                x.append(coords.astype(float));decimals.append(coords.astype(str))
                for scale,arr in [(10000,coarse),(1000000,fine)]:
                    arr.append([[int(round(v*scale)) for v in row] for row in coords])
                w.writerow([t,kind,i,ident,method,model,chain,sha,len(coords),label])
            np.savez_compressed(scratch/f'{t}_{kind}.npz',names=names,coords=np.array(x),coarse=np.array(coarse,np.int64),
                                fine=np.array(fine,np.int64),decimals=np.array(decimals),geometry_class=np.array(ids))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('src','scratch','manifest'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.src,a.scratch,a.manifest)
