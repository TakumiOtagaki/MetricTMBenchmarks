"""Count co-clustered pairs on the two R2454 rosters and retain each assignment."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.gcaa_fit_control import cpu


def run(args):
    with np.load(args.graph) as graph:
        state = graph['state']
        ids = graph['id']
    position = {model: i for i, model in enumerate(ids)}
    def qualifies(left, right):
        i, j = sorted((position[left], position[right]))
        return state[i * (2 * len(ids) - i - 1) // 2 + j - i - 1] == 1
    with (args.results/'qtm_counts.csv').open('x') as stream:
        out = csv.writer(stream)
        out.writerow('pool repeat clusters pairs_in_clusters true_in_clusters true_outside cpu_s wall_s'.split())
        for tag in ['enriched250', 'frozen1000']:
            models = [int(s) for s in (args.results/(tag+'.txt')).read_text().splitlines()]
            truth = sum(qualifies(i, j) for i, j in combinations(models, 2))
            for rep in range(2):
                with TemporaryDirectory() as tmp:
                    clusters = Path(tmp)/'clusters'
                    cmd = [args.binary, '-dir', str(args.files.resolve())+'/', args.files/(tag+'.list'),
                           '-mol', 'RNA', '-TMcut', '0.8', '-o', clusters]
                    wall, start = perf_counter(), cpu()
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
                    elapsed, used = perf_counter()-wall, cpu()-start
                    groups = [[int(re.fullmatch(r'm(\d+)\.cif(?::A)?', w).group(1)) for w in row.split()]
                              for row in clusters.read_text().splitlines()]
                if sorted(m for g in groups for m in g) != sorted(models):
                    raise ValueError('incomplete cluster partition')
                record = args.results/(tag+'-qtm-clusters.txt')
                if rep == 0:
                    with record.open('x') as f:
                        for group in groups:
                            print(*group, file=f)
                elif groups != [list(map(int, row.split())) for row in record.read_text().splitlines()]:
                    raise ValueError('cluster partition changed')
                pairs = [pair for g in groups for pair in combinations(g, 2)]
                found = sum(qualifies(*pair) for pair in pairs)
                out.writerow([tag, rep, len(groups), len(pairs), found, truth-found, used, elapsed])
                stream.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph', 'results', 'files', 'binary'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
