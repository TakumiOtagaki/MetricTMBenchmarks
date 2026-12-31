"""Compare equal-size TM-certificate and optimal-RMSD neighborhoods on AdK-DIMS."""
import argparse
import csv
from pathlib import Path

import MDAnalysis as mda
import numpy as np

from benchmarks.md_order_pilot import CUTOFFS, fit_open_pairs, screen_stream
from benchmarks.md_prepare import SOURCES, file_digest
from benchmarks.test_split import SEED, fit


def domain_angles(folder, coords):
    """The geometry centers and angle conventions in Beckstein et al. (2009)."""
    source = SOURCES['adk_dims']
    files = [folder / source[key] for key in ('top', 'traj')]
    for path, known in zip(files, source['hashes']):
        if file_digest(path, source['digest']) != known:
            raise ValueError(f'Input checksum mismatch: {path}')
    universe = mda.Universe(*(str(path) for path in files))
    selections = [(115, 125), (90, 100), (35, 55), (179, 185), (125, 153)]
    groups = [universe.select_atoms(f'resid {low}:{high} and (backbone or name CB)')
              for low, high in selections]

    def angle(a, vertex, b):
        u, v = a-vertex, b-vertex
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v))

    out = []
    ca = universe.select_atoms('protein and name CA')
    for i, _ in enumerate(universe.trajectory):
        np.testing.assert_array_equal(ca.positions, coords[i])
        hinge, core_nmp, nmp, core_lid, lid = (g.center_of_geometry() for g in groups)
        out.append([angle(hinge, core_nmp, nmp), angle(core_lid, hinge, lid)])
    return np.array(out)


def compare(folder, source, output):
    with np.load(source) as archive:
        coords = archive['coords'].astype(np.float64)
        np.testing.assert_array_equal(archive['resids'], np.arange(1, 215))
    angles = domain_angles(folder, coords)
    n, length = coords.shape[:2]
    if n != len(angles) or n != 98:
        raise ValueError('Prepared coordinates must match the complete trajectory')
    d = max(.5, 1.24*np.cbrt(length-15)-1.8)
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length).reshape(-1, 2) for _ in range(8)])
    states, _ = screen_stream(coords, np.arange(n), d, edges)
    refined = fit_open_pairs(coords, d, states)
    later, earlier = np.tril_indices(n, -1)
    separation = later-earlier
    angle_delta = np.abs(angles[later]-angles[earlier])
    rmsd = np.empty(len(later))
    for start in range(0, len(later), 128):
        ids = slice(start, start+128)
        x, y = coords[earlier[ids]], coords[later[ids]]
        fitted = fit(x, y, np.ones((1, length, 1)))
        rmsd[ids] = np.sqrt(np.square(fitted-y).sum(axis=2).mean(axis=1))
    rmsd_order = np.argsort(rmsd, kind='stable')
    with output.open('w') as out:
        writer = None
        for col, tau in enumerate(CUTOFFS):
            tm_ids = np.flatnonzero((states[:, col] == 1) | ((states[:, col] == 0) & (refined >= tau)))
            rmsd_ids = rmsd_order[:len(tm_ids)]
            common = len(np.intersect1d(tm_ids, rmsd_ids))
            for method, ids in [('TM certificates', tm_ids), ('lowest RMSD', rmsd_ids)]:
                row = dict(tau=tau, method=method, pairs=len(ids), overlap=common,
                           rmsd_cutoff_if_ranked=rmsd[rmsd_ids[-1]], median_lag=np.median(separation[ids]),
                           median_rmsd_A=np.median(rmsd[ids]))
                for k, domain in enumerate(['NMP', 'LID']):
                    row[f'median_delta_{domain}_deg'] = np.median(angle_delta[ids, k])
                    row[f'p90_delta_{domain}_deg'] = np.percentile(angle_delta[ids, k], 90)
                if writer is None:
                    writer = csv.DictWriter(out, row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.folder, args.source, args.output)
