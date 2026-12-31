"""Time exhaustive US-align vs screening followed by the same executable."""
import csv
import gzip
import itertools
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.test_split import index, matching, rna_scale, sites, OUT, SEED


def execute(binary, arguments, ids, length):
    output = subprocess.run([binary,*arguments,'-mol','RNA','-TMscore','1','-outfmt','2'],
                            check=True, capture_output=True, text=True)
    result = {}
    for line in output.stdout.splitlines():
        if not line or line.startswith('#'):
            continue
        a,b,s1,s2,_,_,_,_,n,m,k = line.split()
        if (int(n),int(m),int(k)) != (length,)*3 or s1!=s2:
            raise ValueError(line)
        key = tuple(ids[Path(name.split('.cif')[0]).name] for name in (a,b))
        if key in result:
            raise ValueError(key)
        result[key] = float(s1)
    return result


def benchmark(binary,cache,repeat=0,fasta_dir=None):
    groups = defaultdict(list)
    for r in csv.DictReader((OUT/'manifest.csv').open()):
        if r['status']=='ok':
            groups[r['target']].append(r)
    path = str(cache.resolve())+'/'
    timefile = OUT/('usalign_times.csv' if repeat==0 else f'usalign_times_r{repeat}.csv')
    if fasta_dir is not None:
        from benchmarks.cif_trace import read_trace
        timefile = OUT/f'usalign_cif_r{repeat}.csv'
    # The pair scores are checked in every repeat; save one full score table.
    rawpath = OUT/'usalign_pairs.csv.gz' if repeat==0 and fasta_dir is None else Path('/dev/null')
    with tempfile.TemporaryDirectory() as tmp, timefile.open('w') as f, gzip.open(
            rawpath,'wt') as raw:
        listing = Path(tmp)/'list'
        w,pw = csv.writer(f),csv.writer(raw)
        w.writerow('target L full_s hybrid_s full_calls hybrid_calls deferred disagreements ambiguous_print'.split())
        pw.writerow('target i j usalign stage hybrid_score'.split())
        for order,(t,rows) in enumerate(sorted(groups.items())):
            names = [r['sha256'] for r in rows]
            ids = {s:i for i,s in enumerate(names)}
            n = len(rows)
            length = int(rows[0]['length'])
            tau = .8
            def full():
                listing.write_text(''.join(s+'.cif\n' for s in names))
                return execute(binary,['-dir',path,str(listing)],ids,length)
            def hybrid():
                if fasta_dir is None:
                    coords = np.stack([np.load(cache/(s+'.npy')) for s in names])
                else:
                    seq = ''.join((fasta_dir/(t+'.fasta')).read_text().splitlines()[1:])
                    traces = [read_trace((cache/(s+'.cif')).read_bytes(),seq)[2] for s in names]
                    coords = np.stack(traces)
                poses,lens = index(coords,SEED+int(t,36))
                i,j = np.triu_indices(n,1)
                d = rna_scale(length)
                lo = sites(poses[i],poses[j],d).mean(axis=1)
                hi = matching(lens,i,j,d,length)
                deferred = (lo<tau)&(hi>=tau)
                values = {}
                calls = 0
                for a in np.unique(i[deferred]):
                    dest = j[(i==a)&deferred]
                    listing.write_text(''.join(names[b]+'.cif\n' for b in dest))
                    part = execute(binary,[path+names[a]+'.cif','-dir2',path,str(listing)],ids,length)
                    if set(part)!={(a,b) for b in dest}:
                        raise ValueError('US-align omitted a requested pair')
                    values.update(part)
                    calls+=1
                return lo,hi,values,calls
            for mode in (['full','hybrid'] if (order+repeat)%2==0 else ['hybrid','full']):
                start = perf_counter()
                if mode=='full':
                    scores = full()
                    full_s = perf_counter()-start
                else:
                    lo,hi,deferred,calls = hybrid()
                    hybrid_s = perf_counter()-start
            pairs = list(itertools.combinations(range(n),2))
            if set(scores)!=set(pairs):
                raise ValueError('incomplete all-pairs output')
            diff = ambiguous = 0
            for idx,key in enumerate(pairs):
                full_score = scores[key]
                stage = 'common' if lo[idx]>=tau else 'matching' if hi[idx]<tau else 'USalign'
                if stage=='USalign' and deferred[key]!=full_score:
                    raise ValueError('batch and row US-align differ')
                value = deferred.get(key,lo[idx] if stage=='common' else hi[idx])
                diff+=int((value>=tau)!=(full_score>=tau))
                ambiguous+=int(full_score==tau)
                pw.writerow([t,*key,full_score,stage,value])
            w.writerow([t,length,full_s,hybrid_s,1,calls,len(deferred),diff,ambiguous])
            f.flush()


if __name__=='__main__':
    benchmark(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0,
              Path(sys.argv[4]) if len(sys.argv)>4 else None)
