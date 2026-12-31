"""Compare qTMclust partitions with and without a supplied ungapped alignment."""
import csv
import gzip
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def run(binary, cache, fasta):
    data = Path('results/test42')
    inputs, positive = defaultdict(list), defaultdict(set)
    with (data/'manifest.csv').open() as f:
        for r in csv.DictReader(f):
            if r['status'] == 'ok':
                inputs[r['target']].append(cache/(r['sha256']+'.cif'))
    with gzip.open(data/'pairs.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if r['scale'] == 'rna' and max(float(r['common']), float(r['refined'])) >= .8:
                positive[r['target']].add((int(r['i']), int(r['j'])))
    assert sum(map(len, positive.values())) == 982
    with open('results/comparators/qtm_alignment.csv','w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('target repeat supplied seconds listed qualifying below shared'.split())
        for index, (target, paths) in enumerate(sorted(inputs.items())):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                listing, alignment = folder/'files', folder/'match'
                for i, path in enumerate(paths):
                    (folder/f'{i}.cif').symlink_to(path.resolve())
                listing.write_text(''.join(f'{i}.cif\n' for i in range(len(paths))))
                seq = ''.join((fasta/(target+'.fasta')).read_text().splitlines()[1:])
                assert '-' not in seq
                alignment.write_text(f'>first\n{seq}\n>second\n{seq}\n')
                sets = {}
                for repeat in range(3):
                    for supplied in [(index+repeat)%2, 1-(index+repeat)%2]:
                        groups = folder/f'groups-{repeat}-{supplied}'
                        args = [binary,'-dir',tmp+'/',listing,'-mol','RNA','-TMcut','0.8','-o',groups]
                        if supplied:
                            args += ['-I', alignment]
                        start = perf_counter()
                        subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
                        elapsed = perf_counter()-start
                        partition = [[int(x.split('.cif')[0]) for x in line.split()]
                                     for line in groups.read_text().splitlines()]
                        assert sorted(sum(partition, [])) == list(range(30))
                        edges = {p for group in partition for p in combinations(sorted(group), 2)}
                        assert sets.setdefault(supplied, edges) == edges
                        sets[repeat, supplied] = elapsed
                    for supplied in [0,1]:
                        edges = sets[supplied]
                        out.writerow([target, repeat, supplied, sets[repeat, supplied], len(edges),
                                      len(edges & positive[target]), len(edges - positive[target]),
                                      len(sets[0] & sets[1])])
                    f.flush()


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
