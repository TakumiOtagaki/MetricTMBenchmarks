"""Prepare 152 distinct coordinate traces per target from Level 1."""
import hashlib
import csv
from collections import defaultdict
from pathlib import Path
import sys
import tarfile

import numpy as np

from benchmarks.cif_trace import read_trace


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
                raw = archive.extractfile(member).read()
                _, dec, coords = read_trace(raw, sequences[target])
                pools[target][member.name] = coords, dec, hashlib.sha256(raw).hexdigest()
    assert sum(map(len, pools.values())) == len(names)
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    with open(sys.argv[3],'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target id member sha256'.split())
        for t,rows in sorted(pools.items()):
            seen={}
            for k,(x,dec,h) in sorted(rows.items()):
                if x is None or x.tobytes() in seen:
                    continue
                w.writerow([t,len(seen),k,h])
                seen[x.tobytes()]=(x,dec)
            assert len(seen)==152
            xyz,decimal=zip(*seen.values())
            np.save(out/(t+'.npy'),np.stack(xyz))
            np.savez(out/(t+'.npz'),decimal=np.array(decimal))

if __name__=='__main__':
    run(Path(sys.argv[1]))
