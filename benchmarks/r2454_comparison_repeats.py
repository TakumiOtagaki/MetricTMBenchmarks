"""Repeat matched 22-site pool timings serially, retaining compact run records."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.gcaa_fit_control import cpu


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def check_roster(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as f:return hashlib.sha256(f.read()).hexdigest()


def run(a):
    with a.output.open('x') as stream:
        result=csv.writer(stream,lineterminator='\n')
        result.writerow('repeat pool method cutoff pairs qualifying open cpu_s wall_s result_digest'.split())
        for rep in range(a.repeats):
            order=['fits','80','90','91']
            order=order[rep:]+order[:rep]
            for tag in ('enriched250','frozen1000'):
                roster=a.results/(tag+'.txt')
                for label in order:
                    with TemporaryDirectory() as scratch:
                        dest=Path(scratch)/'out'
                        tagdir=a.results/(tag+'-'+label)
                        if label=='fits':
                            cmd=['benchmarks.r2454_fit_control','run',a.cache,roster,a.files,a.binary,dest]
                        elif label=='80':
                            cmd=['benchmarks.complete_threshold',a.work/('subset-'+tag),a.rigid,dest,'--mode','4','--coarse-depth','23',
                                 '--rotation-kernels',a.rotation,'--stationary',a.stationary,'--curvature',a.curvature]
                        else:
                            cmd=['benchmarks.r2454_high_scores',a.grid,a.rigid,dest,'--cutoff',label+'/100','--roster',roster]
                        wall=perf_counter();start=cpu()
                        subprocess.run([sys.executable,'-m',*map(str,cmd)],check=True,stdout=subprocess.DEVNULL)
                        duration=perf_counter()-wall;used=cpu()-start
                        if label=='fits':
                            for r in read(dest/'timings.csv'):
                                m=r['method'];name=m+'_hits.csv.gz'
                                sha=check_roster(dest/name)
                                if sha!=check_roster(tagdir/name):raise ValueError('different fit output')
                                for threshold in ('80','90','91'):
                                    result.writerow((rep,tag,m,threshold,r['pairs'],r['above'+threshold],'',r['cpu_s'],r['wall_s'],sha))
                        else:
                            name='pairs.csv' if label=='80' else 'retained.csv'
                            sha=check_roster(dest/name)
                            if sha!=check_roster(tagdir/name):raise ValueError('different terminal certificates')
                            if label=='80':
                                row,=read(dest/'timings.csv');count,yes,opened=row['pairs'],row['A'],row['U']
                            else:
                                row=json.loads((dest/'summary.json').read_text());count,yes,opened=row['pairs'],row['accepted'],row['unresolved']
                            result.writerow((rep,tag,'certified',label,count,yes,opened,used,duration,sha))
                        stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('results','cache','grid','files','binary','work','rigid','rotation','stationary','curvature','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--repeats',type=int,default=2)
    run(p.parse_args())
