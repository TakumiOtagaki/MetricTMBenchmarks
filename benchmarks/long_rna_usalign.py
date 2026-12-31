"""Compare screened fitting with US-align on identical seeded, rounded subpools."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.feedback_length_control import measure
from benchmarks.long_rna_pools import load_pool, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'extracted', 'binary', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with args.output.open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('target L trace_ids pairs fit_all_cpu_s screen_plus_fit_cpu_s usalign_cpu_s screen_plus_fit_hits usalign_displayed_hits still_open'.split())
        for target in ('7PTK', '7PTL', '7PTQ', '7PTS', '7QDU'):
            xyz, _ = load_pool(args.data, args.extracted, target)
            ids = np.sort(np.random.default_rng(1215).choice(len(xyz), 12, replace=False))
            co = np.round(xyz[ids], 3)
            seq = ''.join((args.data/'RNA3D_decoys/level1/fasta'/(target+'.fasta')).read_text().splitlines()[1:])
            _, _, full = run(co, False)
            labels, after, fast = run(co, True)
            stats = measure(co, seq, args.binary)
            w.writerow([target, len(seq), ' '.join(map(str,ids)), stats[1], full, fast, stats[-3],
                        int(sum(labels=='A')+sum(after>=.8)), stats[-1], sum((labels=='O') & (after<.8))])
            f.flush()


if __name__ == '__main__':
    main()
