"""Extract a fixed-correspondence MD trace from either of the two pinned deposits."""
import argparse
import hashlib
import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import minimize_vectors


SOURCES = {
    'adk_dims': {
        'molecule': 'protein', 'top': 'test-adk.psf', 'traj': 'test-adk.dcd',
        'doi': '10.1016/j.jmb.2009.09.009', 'digest': 'sha256',
        'hashes': ('96cec916c4b5b19a7acb91bd1e672fb9c8b032aee1e7f0868a50655902c9b5b8',
                   '859a5bd9e7de45a0f2401f7971c5ffc296168e7c23f6f65382bde7c1686c19f1'),
        'residues': 214, 'atoms': 3341,
    },
    'gcaa': {
        'molecule': 'rna', 'top': 'rna.pdb', 'traj': 'rna.xtc',
        'doi': '10.5281/zenodo.7740660', 'digest': 'md5',
        'hashes': ('58b6e5ae10d39f64666f4a584d5497f2', '7bd2d15ab5316e64b1ab4b177da7088e'),
        'residues': 8, 'atoms': 170,
    },
}


def file_digest(path, method):
    digest = hashlib.new(method)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def backbone(residues, molecule):
    """Ordered heavy-atom bond path containing every comparison site exactly once."""
    path, sites = [], []
    for i, residue in enumerate(residues):
        if molecule == 'protein':
            names = ['N', 'CA', 'C']
            site = 'CA'
        else:
            names = ['P', "O5'", "C5'", "C4'", "C3'", "O3'"]
            if i == 0:
                names = names[1:]
            site = "C3'"
        for name in names:
            indices = residue.atoms.indices[residue.atoms.names == name]
            if len(indices) != 1:
                raise ValueError(f'{residue} requires one {name} atom; found {len(indices)}')
            if name == site:
                sites.append(len(path))
            path.append(indices[0])
    return np.array(path), np.array(sites)


def prepare(dataset, folder, output, metadata):
    source = SOURCES[dataset]
    inputs = [folder / source[key] for key in ('top', 'traj')]
    for path, known in zip(inputs, source['hashes']):
        if file_digest(path, source['digest']) != known:
            raise ValueError(f'{path}: checksum differs from pinned record')
    # MDAnalysis converts DCD and XTC to its base length unit (angstrom).
    universe = mda.Universe(*(str(p) for p in inputs), convert_units=True)
    residues = universe.residues
    if (len(universe.atoms) != source['atoms'] or len(residues) != source['residues']
            or len(universe.segments) != 1 or len(set(residues.resids)) != len(residues)):
        raise ValueError('Topology does not match the expected single-chain structure')
    path, sites = backbone(residues, source['molecule'])
    count = len(universe.trajectory)
    coords = np.empty((count, len(residues), 3), dtype=np.float32)
    times = np.empty(count)
    corrected = 0
    bond_min, bond_max = np.inf, 0.0
    for i, frame in enumerate(universe.trajectory):
        xyz = frame.positions[path].astype(np.float64)
        bonds = np.diff(xyz, axis=0)
        lengths = np.linalg.norm(bonds, axis=1)
        if np.any(lengths > 2.2):
            if frame.dimensions is None:
                raise ValueError(f'Missing periodic box for disconnected frame {i}')
            bonds = minimize_vectors(bonds, frame.dimensions)
            lengths = np.linalg.norm(bonds, axis=1)
            xyz[1:] = xyz[0] + np.cumsum(bonds, axis=0)
            corrected += 1
        if not np.isfinite(lengths).all() or lengths.min() < 0.8 or lengths.max() > 2.2:
            raise ValueError(f'Implausible covalent backbone geometry at frame {i}')
        coords[i] = xyz[sites]
        times[i] = frame.time
        bond_min = min(bond_min, float(lengths.min()))
        bond_max = max(bond_max, float(lengths.max()))
    np.savez(output, coords=coords, times_from_reader_ps=times, resids=residues.resids,
             resnames=residues.resnames.astype(str), molecule=source['molecule'])
    summary = {
        'system': dataset, 'doi': source['doi'], 'frames': count, 'residues': len(residues),
        'atoms': len(universe.atoms), 'molecule': source['molecule'], 'coords_unit': 'angstrom',
        'site': "C3'" if source['molecule'] == 'rna' else 'CA',
        'coord_dtype': str(coords.dtype), 'MDAnalysis': mda.__version__, 'numpy': np.__version__,
        'frames_requiring_whole_chain_reconstruction': corrected,
        'backbone_bond_range_angstrom': [bond_min, bond_max],
        'source_file_checksums': dict(zip([p.name for p in inputs], source['hashes'])),
        'checksum_algorithm': source['digest'],
        'distinct_coordinate_arrays': len(np.unique(coords.reshape(count, -1), axis=0)),
        'runs_of_distinct_consecutive_coordinates': int(np.count_nonzero(np.any(np.diff(coords, axis=0), axis=(1, 2)))) + 1,
    }
    metadata.write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=SOURCES)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('metadata', type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.folder, args.output, args.metadata)
