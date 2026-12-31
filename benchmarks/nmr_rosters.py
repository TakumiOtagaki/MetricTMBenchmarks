"""Extract every deposited conformer for the existing 42-target RNA3D-Decoy split."""
import argparse
import csv
import hashlib
from fractions import Fraction
from pathlib import Path

import gemmi
import numpy as np

from benchmarks.fractional_pilot import groups
from benchmarks.cif_trace import read_trace


def run(natives,fasta,cache,dest,manifest,remaining_natives=False):
    store={}
    with manifest.open('x') as f:
        log=csv.writer(f,lineterminator='\n')
        log.writerow('target method deposited_models length status native_sha256'.split())
        rosters=groups()
        if remaining_natives:
            rosters={path.stem:[] for path in natives.glob('*.cif') if path.stem not in rosters}
        for target,models in sorted(rosters.items()):
            raw=(natives/(target+'.cif')).read_bytes()
            sha=hashlib.sha256(raw).hexdigest()
            block=gemmi.cif.read_string(raw.decode()).sole_block()
            methods=[gemmi.cif.as_string(s) for s in block.find_values('_exptl.method')]
            seq=''.join((fasta/(target+'.fasta')).read_text().splitlines()[1:])
            ns=sorted(set(map(int,block.find_values('_atom_site.pdbx_PDB_model_num'))))
            status='included'
            if 'SOLUTION NMR' not in methods:status='different_method'
            elif len(ns)<2:status='single_conformer'
            if status=='included':
                ids=['label_atom_id','label_asym_id','label_seq_id','label_comp_id','label_alt_id','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']
                rows=[list(r) for r in block.find('_atom_site.',ids) if gemmi.cif.as_string(r[0])=="C3'"]
                native=[];grid=[];medium=[]
                for n in ns:
                    atoms=[r for r in rows if int(r[5])==n]
                    if len({r[1] for r in atoms})!=1 or any(not r[2].isdigit() or r[4] not in ('.','?') for r in atoms):
                        status='ambiguous_or_incomplete_chain';break
                    atoms.sort(key=lambda r:int(r[2]))
                    if [(int(r[2]),r[3]) for r in atoms]!=list(enumerate(seq,1)):
                        status='ambiguous_or_incomplete_chain';break
                    dec=[r[6:9] for r in atoms];v=np.asarray(dec,dtype=float)
                    if not np.isfinite(v).all(): raise ValueError(target)
                    native.append(v)
                    grid.append([[round(Fraction(c)*10000) for c in row] for row in dec])
                    medium.append([[round(Fraction(c)*100000) for c in row] for row in dec])
                if status=='included':
                    # Separated predicted-model arrays use the same site order as the native.
                    decoy=[];dgrid=[];dmedium=[]
                    for model in models:
                        h=model['sha256'];source=(cache/(h+'.cif')).read_bytes()
                        if hashlib.sha256(source).hexdigest()!=h:raise ValueError(h)
                        _,dec,v=read_trace(source,seq)
                        if v is None:raise ValueError(h)
                        decoy.append(v);dgrid.append([[round(Fraction(c)*10000) for c in xyz] for xyz in dec])
                        dmedium.append([[round(Fraction(c)*100000) for c in xyz] for xyz in dec])
                    store[target+'_models']=np.array(ns)
                    store[target+'_native']=np.array(native)
                    store[target+'_pred']=np.asarray(decoy,dtype=float).reshape(-1,len(seq),3)
                    store[target+'_grid']=np.array(grid+dgrid,dtype=np.int64)
                    store[target+'_medium']=np.array(medium+dmedium,dtype=np.int64)
            log.writerow([target,' + '.join(methods),len(ns),len(seq),status,sha])
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(dest,**store)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('natives','fasta','cache','dest','manifest'):p.add_argument(k,type=Path)
    p.add_argument('--remaining-natives',action='store_true',help='Use all archive entries outside the original 42; native conformers only.')
    a=p.parse_args();run(a.natives,a.fasta,a.cache,a.dest,a.manifest,a.remaining_natives)
