"""Score predictor-balanced base-pair votes on the five mixed-clique RNA targets."""
import argparse
import csv
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import gemmi

DATA = Path(__file__).resolve().parents[1] / "results/test42"


def annotate(path, sequence, executable):
    block = gemmi.cif.read(str(path)).sole_block()
    fields = ("label_asym_id label_seq_id label_comp_id label_atom_id type_symbol "
              "Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num label_alt_id").split()
    atoms = []
    residues = {}
    chains = set()
    for chain, pos, base, name, element, x, y, z, model, alt in block.find('_atom_site.', fields):
        if model != '1' or alt not in ('.', '?', 'A') or not pos.isdigit():
            continue
        chains.add(chain)
        i = int(pos)
        assert base == sequence[i - 1], (path, i, base)
        residues[i] = base
        name = gemmi.cif.as_string(name)
        atoms.append(f"ATOM  {len(atoms)+1:5} {name:>4} {base:>3} A{i:4}    "
                     f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00  0.00          {element:>2}")
    assert len(chains) == 1 and len(residues) == len(sequence), path
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        (wd / 'input.pdb').write_text('\n'.join(atoms + ['END']) + '\n')
        subprocess.run([str(executable), '-i=input.pdb', '--json', '-o=out.json'],
                       cwd=wd, check=True, capture_output=True)
        result = json.loads((wd / 'out.json').read_text())
    ids = {nt['nt_id']: nt['nt_resnum'] for nt in result['nts']}
    assert set(ids.values()) == set(residues), path
    return {tuple(sorted((ids[b['nt1']], ids[b['nt2']]))) for b in result.get('pairs', [])
            if b['LW'] == 'cWW' and b['bp'] in ('G-C','C-G','A-U','U-A','G-U','U-G')}


def vote(models):
    counts = defaultdict(Counter)
    totals = Counter()
    for method, pairs in models:
        counts[method].update(pairs)
        totals[method] += 1
    candidates = set().union(*counts.values())
    return {p for p in candidates if sum(Fraction(c[p], totals[m]) for m,c in counts.items())
            > Fraction(len(counts), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache', 'native', 'fasta', 'dssr', 'output'):
        ap.add_argument(arg, type=Path)
    a = ap.parse_args()
    with (DATA / 'consensus_groups.csv').open() as f:
        groups = {r['target']: list(map(int,r['members'].split())) for r in csv.DictReader(f)
                  if r['tau'] == '0.8' and int(r['n_methods']) > 1}
    rows = defaultdict(list)
    with (DATA / 'manifest.csv').open() as f:
        for row in csv.DictReader(f):
            rows[row['target']].append(row)
    results = []
    details = []
    for target, members in sorted(groups.items()):
        seq = ''.join((a.fasta / (target+'.fasta')).read_text().splitlines()[1:])
        native = annotate(a.native / (target+'.cif'),seq,a.dssr)
        models = [(r['method'],annotate(a.cache / (r['sha256']+'.cif'),seq,a.dssr))
                  for r in rows[target]]
        clique = [models[i] for i in members]
        methods = {m for m,_ in clique}
        for rule, pool in [('all',models), ('same_methods',[x for x in models if x[0] in methods]),
                           ('clique',clique)]:
            pairs = vote(pool)
            for i, j in sorted(pairs | native):
                details.append([target,rule,i,j,int((i,j) in native),int((i,j) in pairs)])
            tp = len(pairs & native)
            results.append([target,rule,len(pool),len({m for m,_ in pool}),len(native),len(pairs),
                            tp,len(pairs-native),len(native-pairs),2*tp/(len(native)+len(pairs))])
    with a.output.open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target rule models methods reference calls tp fp fn f1'.split())
        w.writerows(results)
    with a.output.with_name(a.output.stem + '_pairs.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target rule i j reference called'.split())
        w.writerows(details)


if __name__ == '__main__':
    main()
