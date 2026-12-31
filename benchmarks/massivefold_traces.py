"""Extract strictly aligned protein C-alpha traces; retain original model names."""
import sys
import tarfile
from pathlib import Path
import numpy as np


def prepare(archive, destination):
    rows = []
    reference = None
    with tarfile.open(archive,'r|gz') as members:
        for member in members:
            if not member.isfile() or not member.name.endswith('.pdb'):
                continue
            keys, coords = [], []
            for line in members.extractfile(member):
                if line.startswith(b'ATOM  ') and line[12:16].strip()==b'CA':
                    if line[16:17]!=b' ':
                        raise ValueError('Ambiguous altloc in '+member.name)
                    keys.append((line[21:22],line[22:27],line[17:20]))
                    coords.append([float(line[a:a+8]) for a in (30,38,46)])
            if reference is None:
                reference = keys
            if (len(keys)!=120 or keys!=reference or len({k[:2] for k in keys})!=120
                    or len({k[0] for k in keys})!=1 or not np.isfinite(coords).all()):
                raise ValueError('Inconsistent C-alpha trace: '+member.name)
            rows.append((member.name,coords))
    rows.sort()
    names, coords = zip(*rows)
    if len(set(names))!=8040 or len(names)!=8040:
        raise ValueError('Unexpected archive model inventory')
    np.savez(destination,names=names,coords=np.asarray(coords),
             residues=[k[2].decode().strip() for k in reference])


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
