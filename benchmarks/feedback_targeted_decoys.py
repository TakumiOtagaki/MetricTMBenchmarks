"""Probe two targets flagged by the coverage survey with ten distinct archived files per method."""
import argparse
import csv
from pathlib import Path
import tarfile
import tempfile

from benchmarks.feedback_decoy_controls import audit


def run(source, output, level, targets):
    selected={}
    with (source/(level+'.models.tsv')).open() as stream:
        groups={}
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['target_id'] in targets:
                groups.setdefault((row['target_id'],row['method']),set()).add(row['decoy_member'])
        for (target,method),names in sorted(groups.items()):
            for k,member in enumerate(sorted(names)[:10]):
                selected[member]=(target,f'{method}-{k+1:02}')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with tarfile.open(source/(level+'.tar.gz'),'r|gz') as arc:
            for m in arc:
                if m.name in selected:
                    path=root/m.name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(arc.extractfile(m).read())
        roster=root/'coordinates.tsv'
        with roster.open('w') as f:
            w=csv.writer(f,delimiter='\t')
            w.writerow(('level','target','method','member','status'))
            for member,(target,model) in selected.items():
                w.writerow((level,target,model,member,'ok'))
        audit(roster,source/'RNA3D_decoys',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--level',default='level3');p.add_argument('--targets',nargs='+',default=['2L41','1RKJ'])
    args=p.parse_args();args.output.mkdir(exist_ok=True)
    run(args.source,args.output,args.level,args.targets)
