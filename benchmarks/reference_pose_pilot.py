"""Fixed-correspondence model-to-native pose starts on the RNA3D-Decoy test set."""
import argparse
import csv
import hashlib
import subprocess
from tempfile import TemporaryDirectory

import gemmi
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import OUT, SEED, fit, refinement, rna_scale, sites
from metrictm import matching_features, matching_upper


def pose_scores(models, native, posed, d):
    values = sites(posed, native, d)
    return refinement(models, native, d, values)


def trace_file(folder, name, seq, trace):
    path = Path(folder)/(name+'.pdb')
    with path.open('w') as f:
        for i,(base,(x,y,z)) in enumerate(zip(seq,trace),1):
            f.write(f"ATOM  {i:5d}  C3' {base:>3} A{i:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
        f.write("END\n")
    return path


def reported_scores(binary, files, nativefile, length):
    # Use the same numbered, full-length C3' coordinates as the other fits.
    scores = []
    for path in files:
        result = subprocess.run([binary, path, nativefile, '-mol','RNA','-TMscore','1',
                                 '-outfmt','2'], text=True, capture_output=True, check=True)
        lines = [line for line in result.stdout.splitlines() if line and not line.startswith('#')]
        if len(lines) != 1:
            raise ValueError(f'unexpected output for {path}')
        fields = lines[0].split()
        if fields[2] != fields[3] or tuple(map(int,fields[-3:])) != (length,)*3:
            raise ValueError(f'US-align changed length or normalization: {lines}')
        scores.append(float(fields[2]))
    return np.array(scores)


def reference_trace(raw,seq):
    """Return the labeled C3' trace from the first deposited coordinate model."""
    doc=gemmi.cif.read_string(raw.decode())
    block=doc.sole_block()
    atoms=block.get_mmcif_category('_atom_site.',raw=True)
    keep=[i for i,model in enumerate(atoms['pdbx_PDB_model_num']) if model=='1']
    block.set_mmcif_category('_atom_site.',{k:[v[i] for i in keep] for k,v in atoms.items()},raw=True)
    return read_trace(doc.as_string().encode(),seq)[2]


def run(cache, natives, fasta, output, binary):
    groups = defaultdict(list)
    with (OUT/'manifest.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status']=='ok':
                groups[row['target']].append(row)
    with TemporaryDirectory() as tmp, output.open('x') as stream, output.with_suffix('.targets.csv').open('x') as manifest:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow('target i length d direct_kabsch direct_refined fragment4 random_via4 nearest_via4 usalign upper'.split())
        meta = csv.writer(manifest,lineterminator='\n')
        meta.writerow('target status native_sha256'.split())
        for t, rows in sorted(groups.items()):
            seq = ''.join((fasta/(t+'.fasta')).read_text().splitlines()[1:])
            nativefile = natives/(t+'.cif')
            raw = nativefile.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            # Use the first deposited coordinate model of an NMR ensemble.
            # Score precisely these same atom rows with both fitting programs.
            ref = reference_trace(raw,seq)
            if ref is None:
                meta.writerow((t,'excluded_incomplete_or_ambiguous_native_trace',sha))
                continue
            files = [cache/(r['sha256']+'.cif') for r in rows]
            models = np.stack([read_trace(p.read_bytes(),seq)[2] for p in files])
            n, L = models.shape[:2]
            # Use PDB decimal precision for both backends; sequence positions start at 1.
            ref, models = np.round(ref, 3), np.round(models, 3)
            native = np.broadcast_to(ref, models.shape)
            d = rna_scale(L)
            rng = np.random.default_rng(SEED+int(t,36))
            edges = np.stack([rng.permutation(L)[:2*(L//2)].reshape(-1,2) for _ in range(8)])
            feats = [matching_features(x,edges) for x in models]
            ref_feat = matching_features(ref,edges)
            upper = [matching_upper(f,ref_feat,L,d) for f in feats]
            # Pick intermediates by model-to-model lengths only; no native information.
            distances = np.stack([np.mean(abs(feats-f),axis=(1,2)) for f in feats])
            np.fill_diagonal(distances,np.inf)
            near = np.argsort(distances,axis=1,kind='stable')[:,:4]
            random = np.array([rng.choice(np.delete(np.arange(n),i),4,replace=False) for i in range(n)])
            ones = np.ones((1,L,1))
            direct = fit(models,native,ones)
            initial = sites(direct,native,d).mean(axis=1)
            baseline = pose_scores(models,native,direct,d)
            best = {policy:baseline.copy() for policy in ('fragments','random','near')}
            for k, start in enumerate(np.linspace(0,L-L//2,4,dtype=int)):
                mask = np.zeros_like(ones)
                mask[:,start:start+L//2] = 1
                frag = fit(models,native,mask)
                best['fragments'] = np.maximum(best['fragments'],pose_scores(models,native,frag,d))
                for name, idx in [('random',random),('near',near)]:
                    # Intermediates are already placed by direct Kabsch on the native.
                    # Fitting X on that rigid copy of Y composes the two transforms.
                    posed = fit(models,direct[idx[:,k]],ones)
                    best[name] = np.maximum(best[name],pose_scores(models,native,posed,d))
            external = reported_scores(binary,[trace_file(tmp,str(i),seq,x) for i,x in enumerate(models)],
                                       trace_file(tmp,'ref',seq,ref),L)
            for i in range(n):
                peak = max(best[p][i] for p in best)
                if peak>upper[i]+1e-10 or external[i]>upper[i]+.000051:
                    raise ArithmeticError(f'inverted score interval: {t}, {i}')
                writer.writerow([t,i,L,d,initial[i],baseline[i],best['fragments'][i],
                                 best['random'][i],best['near'][i],external[i],upper[i]])
            meta.writerow((t,'complete',sha))
            stream.flush()
            manifest.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache','natives','fasta','output','binary'):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    run(args.cache,args.natives,args.fasta,args.output,args.binary)
