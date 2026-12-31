"""Extract observed C3' traces from the distributed RNA3DB mmCIF files."""
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import gemmi


def trace(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    points = {}
    for atom, label, alt, model, *xyz in block.find('_atom_site.', [
            'label_atom_id','label_seq_id','label_alt_id','pdbx_PDB_model_num',
            'Cartn_x','Cartn_y','Cartn_z']):
        if model == '1' and alt in ('.','A') and gemmi.cif.as_string(atom) == "C3'":
            if label not in ('.','?'):
                points.setdefault(int(label), xyz)
    return path.stem.replace('-',''), [points[i] for i in sorted(points)]


if __name__ == '__main__':
    root, dest = map(Path, sys.argv[1:])
    paths = sorted((root/'rna3db-mmcifs').glob('*/*/*/*.cif'))
    catalog = json.loads((root/'rna3db-jsons/filter.json').read_text())
    assert len(paths)==len(catalog)==15441 and set(catalog)=={p.stem.replace('-','') for p in paths}
    with Pool(6) as pool, dest.open('w') as out:
        for i,(key,xyz) in enumerate(pool.imap(trace,paths)):
            print(json.dumps([key,xyz],separators=(',',':')),file=out)
            if i%1000==0:
                print(i,flush=True)
