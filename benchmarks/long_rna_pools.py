"""Measure matched all-pair workflows on distinct complete RNA3D-Decoy Level 1 traces."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import SEED, fit, index, matching, refinement, rna_scale, sites


def load_pool(data, extracted, target):
    sequence = ''.join((data / 'RNA3D_decoys/level1/fasta' / (target + '.fasta')).read_text().splitlines()[1:])
    with (data / 'level1.models.tsv').open() as f:
        names = sorted({r['decoy_member'] for r in csv.DictReader(f, delimiter='\t') if r['target_id'] == target})
    coordinates, manifest, seen = [], [], {}
    for name in names:
        raw = (extracted / name).read_bytes()
        _, _, xyz = read_trace(raw, sequence)
        if xyz is None:
            raise ValueError(f'Incomplete trace in {name}')
        digest = hashlib.sha256(xyz.tobytes()).hexdigest()
        if digest not in seen:
            seen[digest] = len(coordinates)
            coordinates.append(xyz)
        manifest.append((target, seen[digest], name, hashlib.sha256(raw).hexdigest(), digest))
    return np.stack(coordinates), manifest


def single(x, y, d):
    pose = fit(x, y, np.ones((1, x.shape[1], 1)))
    return refinement(x, y, d, sites(pose, y, d))


def run(xyz, screen, tau=0.8):
    n, length, _ = xyz.shape
    d = rna_scale(length)
    i, j = np.triu_indices(n, 1)
    score = np.full(len(i), np.nan)
    labels = np.full(len(i), 'O')
    start = process_time()
    if screen:
        frames, features = index(xyz, SEED)
    for k in range(0, len(i), 64):
        ids = np.arange(k, min(k + 64, len(i)))
        a, b = i[ids], j[ids]
        if screen:
            common = sites(frames[a], frames[b], d).mean(axis=1)
            excluded = matching(features, a, b, d, length) < tau
            if np.any((common >= tau) & excluded):
                raise ArithmeticError('inconsistent bounds')
            labels[ids[common >= tau]] = 'A'
            labels[ids[excluded]] = 'R'
            ids = ids[labels[ids] == 'O']
        if len(ids):
            score[ids] = single(xyz[i[ids]], xyz[j[ids]], d)
    return labels, score, process_time() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'extracted', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--repeats', type=int, choices=(1, 3), default=3)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    with (args.out/'timings.csv').open('w') as times, (args.out/'models.csv').open('w') as models, (args.out/'replicates.csv').open('w') as raw:
        samples = csv.writer(raw, lineterminator='\n')
        samples.writerow('target repeat first single_cpu_s screen_plus_fit_cpu_s'.split())
        writer = csv.writer(times, lineterminator='\n')
        roster = csv.writer(models, lineterminator='\n')
        writer.writerow('target L files distinct pairs common_accept match_reject fit_needed fit_accept still_open single_hits common_only single_cpu_s screen_plus_fit_cpu_s'.split())
        roster.writerow('target trace_id member file_sha256 coordinates_sha256'.split())
        for target in ('7PTK', '7PTL', '7PTQ', '7PTS', '7QDU'):
            xyz, manifest = load_pool(args.data, args.extracted, target)
            roster.writerows(manifest)
            base_times, screen_times = [], []
            for rep in range(args.repeats):
                order = (False, True) if rep % 2 == 0 else (True, False)
                for screened in order:
                    if screened:
                        labels, after, timing = run(xyz, True)
                        screen_times.append(timing)
                    else:
                        _, baseline, timing = run(xyz, False)
                        base_times.append(timing)
                samples.writerow([target, rep+1, 'screen' if order[0] else 'single', base_times[-1], screen_times[-1]])
                raw.flush()
            base_time, screen_time = np.median(base_times), np.median(screen_times)
            open_mask = labels == 'O'
            if not np.allclose(baseline[open_mask], after[open_mask]) or np.any((labels=='R') & (baseline>=.8)):
                raise ArithmeticError('inconsistent all-pair results')
            writer.writerow([target, xyz.shape[1], len(manifest), len(xyz), len(labels), sum(labels=='A'),
                             sum(labels=='R'), sum(open_mask), sum(after>=.8), sum(open_mask & (after<.8)),
                             sum(baseline>=.8), sum((labels=='A') & (baseline<.8)), base_time, screen_time])
            times.flush()


if __name__ == '__main__':
    main()
