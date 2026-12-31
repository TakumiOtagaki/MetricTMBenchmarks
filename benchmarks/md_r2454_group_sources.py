"""Identify configurations and random seeds of all members of listed R2454 groups."""
import argparse
import csv
import re
import tarfile
from pathlib import Path
from benchmarks.fractional_source_grids import check_archive


def run(archive,groups_path,out):
    check_archive('R2454',archive)
    with groups_path.open() as f:
        groups=[r['members'].split() for r in csv.DictReader(f)]
    wanted={name for group in groups for name in group}
    found={}
    pattern=r'R2454_all_cifs/Model_(\d+)_(.+)_af3_seed_(\d+)_sample_(\d+)_pred_(\d+)\.cif'
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            m=re.fullmatch(pattern,member.name)
            if m and m[1] in wanted:
                if m[1] in found:raise ValueError('Duplicate Model_ID')
                found[m[1]]=(*m.groups()[1:],member.name)
    if set(found)!=wanted:raise ValueError('Unrecognized filename for a group member')
    with out.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('group','archive_id','configuration','seed','sample','pred','archive_member'))
        for g,group in enumerate(groups):
            for name in group:w.writerow((g+1,name,*found[name]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('archive','groups','output'):p.add_argument(v,type=Path)
    a=p.parse_args();run(a.archive,a.groups,a.output)
