"""Close a dated protein-graph snapshot at complete certificate records."""
import argparse
import csv
import gzip
import hashlib
import io
import os
import zlib
from datetime import datetime,timezone
from pathlib import Path

HEADER='i j cutoff_ticks excluded rotations translations depth seconds work_limit translation_depth'.split()

def main(dest):
    if not (dest/'closed_sweeps.txt').is_file():
        raise ValueError('close new sweeps before freezing existing sweeps')
    stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    files=sorted([*dest.glob('*.p*.csv.gz'),*dest.glob('*.m*.csv.gz'),
                  *dest.glob('*.brackets.csv.gz'),*dest.glob('*.cover*.csv.gz'),*dest.glob('*.final.csv')])
    summary=[]
    for p in files:
        status='complete';raw=p.read_bytes()
        if p.suffix=='.gz':
            try:
                payload=gzip.decompress(raw)
            except EOFError:
                # The writer flushes only after complete certificate records. Keep
                # newline-terminated records and atomically publish a valid trailer.
                if '.p' not in p.name or Path(str(p)+'.time').exists():
                    raise ValueError(f'unexpected unfinished evidence input {p.name}')
                pending=zlib.decompressobj(31);data=pending.decompress(raw)
                end=data.rfind(b'\n')
                if end<0:raise ValueError(f'no complete header in {p.name}')
                payload=data[:end+1];rows=list(csv.reader(io.StringIO(payload.decode())))
                if not rows or rows[0]!=HEADER:raise ValueError(f'unexpected stage format {p.name}')
                for row in rows[1:]:
                    if len(row)!=len(HEADER) or row[3] not in ('0','1') or int(row[0])>=int(row[1]):
                        raise ValueError(f'incomplete certificate {p.name}')
                raw=gzip.compress(payload,mtime=0)
                tmp=p.with_name(p.name+f'.snapshot-{os.getpid()}');tmp.write_bytes(raw);tmp.replace(p)
                # This stage now ends at the snapshot. A writer finishing its
                # original, open inode later cannot replace this frozen timing file.
                when=Path(str(p)+'.time')
                with when.open('x') as f:
                    f.write(f'status,completed_certificate_rows,closed_utc\npartial,{len(rows)-1},{stamp}\n')
                status='partial'
        else:payload=raw
        rows=sum(1 for _ in csv.reader(io.StringIO(payload.decode())))-1
        summary.append((p.name,status,rows,hashlib.sha256(raw).hexdigest(),stamp))
    with (dest/'frozen_graph_inputs.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['input','sweep_status','rows','sha256','snapshot_utc']);w.writerows(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);main(p.parse_args().dest)
