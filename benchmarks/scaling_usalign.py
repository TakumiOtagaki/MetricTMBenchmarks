"""Paired comparison on standardized single-chain traces (100 models each)."""
import argparse
import csv
import gzip
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.test_split import SEED, index, matching, rna_scale, sites


def align(binary, args, mol, length):
    out = subprocess.run([binary,*args,'-TMscore','1','-mol',mol,'-outfmt','2'],
                         text=True,capture_output=True,check=True)
    pairs = {}
    for row in out.stdout.splitlines():
        if row.startswith('#') or not row.strip():
            continue
        x,y,score,other,_,_,_,_,n,m,k = row.split()
        if score!=other or (int(n),int(m),int(k))!=(length,)*3:
            raise ValueError(row)
        a,b = [int(Path(s.split('.pdb')[0]).name) for s in (x,y)]
        if (a,b) in pairs:
            raise ValueError('Repeated pair')
        pairs[a,b] = float(score)
    return pairs


def measure(binary, path, times, pairs):
    with np.load(path) as dataset:
        coords = dataset['coords']
        selected = np.sort(np.random.default_rng(SEED).permutation(len(coords))[:100])
        coords = np.round(coords[selected],3)
        residues = dataset['residues']
    n,length,_ = coords.shape
    protein = path.stem=='T1284'
    mol = 'prot' if protein else 'RNA'
    d = max(.5,1.24*np.cbrt(length-15)-1.8) if protein else rna_scale(length)
    atom = ' CA ' if protein else " C3'"
    tau = .8
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for model,trace in enumerate(coords):
            with (root/f'{model}.pdb').open('w') as f:
                for serial,(res,xyz) in enumerate(zip(residues,trace),1):
                    x,y,z = xyz
                    f.write(f'ATOM  {serial:5d} {atom} {res:>3} A{serial:4d}    '
                            f'{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n')
                f.write('END\n')
        listing = root/'list'
        for rep in range(3):
            for mode in (['full','hybrid'] if rep%2==0 else ['hybrid','full']):
                start = perf_counter()
                if mode=='full':
                    listing.write_text(''.join(f'{i}.pdb\n' for i in range(n)))
                    scores = align(binary,['-dir',folder+'/',listing],mol,length)
                    fulltime = perf_counter()-start
                else:
                    p,feat = index(coords,SEED)
                    accepted,rejected,deferred = set(),set(),{}
                    for a in range(n-1):
                        j = np.arange(a+1,n)
                        i = np.full(len(j),a)
                        yes = sites(p[i],p[j],d).mean(axis=1)>=tau
                        accepted.update((a,b) for b in j[yes])
                        j = j[~yes]
                        if not len(j):
                            continue
                        no = matching(feat,np.full(len(j),a),j,d,length)<tau
                        rejected.update((a,b) for b in j[no])
                        remaining = j[~no]
                        if len(remaining):
                            listing.write_text(''.join(f'{b}.pdb\n' for b in remaining))
                            partial = align(binary,[root/f'{a}.pdb','-dir2',folder+'/',listing],mol,length)
                            if set(partial)!={(a,b) for b in remaining}:
                                raise ValueError('Incomplete fallback')
                            deferred.update(partial)
                    hybridtime = perf_counter()-start
            if len(scores)!=n*(n-1)//2 or set(scores)!=accepted|rejected|set(deferred):
                raise ValueError('Incomplete comparison')
            if any(scores[k]!=v for k,v in deferred.items()):
                raise ValueError('Inconsistent US-align output')
            disagreements = sum(s<tau for k,s in scores.items() if k in accepted)+sum(
                s>=tau for k,s in scores.items() if k in rejected)
            times.writerow([path.stem,n,length,rep,fulltime,hybridtime,len(accepted),len(rejected),
                            len(deferred),disagreements,sum(s==tau for s in scores.values())])
            if rep==0:
                for (a,b),score in scores.items():
                    stage = 'accept' if (a,b) in accepted else 'reject' if (a,b) in rejected else 'USalign'
                    pairs.writerow([path.stem,selected[a],selected[b],score,stage])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('binary',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('out',type=Path)
    args = ap.parse_args()
    with (args.out/'external_times.csv').open('x') as f, gzip.open(args.out/'external_pairs.csv.gz','xt') as g:
        w,p = csv.writer(f),csv.writer(g)
        w.writerow('target N L repeat full_seconds hybrid_seconds early_accept early_reject deferred disagreements threshold_ties'.split())
        p.writerow('target source_index_i source_index_j USalign stage'.split())
        for path in sorted(args.cache.glob('*.npz')):
            measure(args.binary.resolve(),path,w,p)
            f.flush()
