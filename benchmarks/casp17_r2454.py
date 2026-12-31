"""Extract R2454 MassiveFold traces in numeric model-ID order."""
import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
from cif_trace import read_trace

# Released CASP17 target R2454, entity 1.
SEQUENCE = 'GGGCCAUGGGAUGGGAUCUGGG'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    models = {}
    with tarfile.open(args.archive, 'r|gz') as archive:
        for member in archive:
            hit = re.fullmatch(r'R2454_all_cifs/Model_(\d+)_[^/]+\.cif', member.name)
            if not hit:
                continue
            idx = int(hit[1])
            chains, _, coords = read_trace(archive.extractfile(member).read(), SEQUENCE)
            if coords is None or len(chains) != 1 or idx in models:
                raise ValueError(member.name)
            models[idx] = coords
    if len(models) != 9045:
        raise ValueError(f'Expected 9045 models, found {len(models)}')
    indices = sorted(models)
    np.savez_compressed(args.output, coords=np.stack([models[i] for i in indices]), model_id=indices)


if __name__ == '__main__':
    main()
