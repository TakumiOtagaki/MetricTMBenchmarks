"""Export SHA-verified source coordinates for a single deposited ensemble."""
import argparse
import json
from pathlib import Path

from benchmarks.nmr_witness_replay import traces


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('sha256')
    parser.add_argument('fasta',type=Path)
    args=parser.parse_args()
    seq=''.join(args.fasta.read_text().splitlines()[1:])
    print(json.dumps(traces(args.path,seq,args.sha256),default=str))
