"""Measure weight updates on every complete model of the 42 test targets."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import tarfile

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import fit, sites, rna_scale, index, matching, SEED


def run(data):
    with open("results/test42/manifest.csv") as stream:
        targets = {r["target"] for r in csv.DictReader(stream)}
    assert len(targets) == 42
    sequences = {t: "".join((data / f"RNA3D_decoys/level1/fasta/{t}.fasta").read_text().splitlines()[1:]) for t in targets}
    with (data / "level1.models.tsv").open() as stream:
        names = {r["decoy_member"]: r["target_id"] for r in csv.DictReader(stream, delimiter="\t") if r["target_id"] in targets}
    pools = defaultdict(dict)
    with tarfile.open(data / "level1.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name in names:
                target = names[member.name]
                _, _, coords = read_trace(archive.extractfile(member).read(), sequences[target])
                pools[target][member.name] = coords
    assert sum(map(len, pools.values())) == len(names)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("target length files complete distinct pairs k0 k1 k2 k5 k10 shared excluded remaining max_gain median_gain".split())
    for target in sorted(targets):
        rows = pools[target]
        valid = [rows[k] for k in sorted(rows) if rows[k] is not None]
        xyz = np.stack(list({x.tobytes(): x for x in valid}.values()))
        n, length, _ = xyz.shape
        d = rna_scale(length)
        a, b = np.triu_indices(n, 1)
        posed, lengths = index(xyz, SEED + int(target,36))
        counts = np.zeros(11, dtype=int)
        gains = []
        shared = excluded = 0
        for start in range(0, len(a), 128):
            i, j = a[start:start+128], b[start:start+128]
            x, y = xyz[i], xyz[j]
            w = np.ones((1,length,1))
            accept = sites(posed[i], posed[j], d).mean(axis=1) >= .8
            reject = matching(lengths, i, j, d, length) < .8 - 1e-10
            shared += accept.sum()
            excluded += reject.sum()
            for k in range(11):
                q = sites(fit(x,y,w), y, d)
                score = q.mean(axis=1)
                if k == 0:
                    initial = score
                else:
                    assert np.all(score >= previous - 1e-10)
                counts[k] += np.count_nonzero(score >= .8)
                previous = score
                w = q[:,:,None]**2
            assert not np.any(reject & (accept | (score >= .8)))
            gains.extend(score-initial)
        writer.writerow([target,length,len(rows),len(valid),n,len(a),*counts[[0,1,2,5,10]],shared,excluded,len(a)-shared-excluded,max(gains),np.median(gains)])
        sys.stdout.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
