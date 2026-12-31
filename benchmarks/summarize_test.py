"""Summarize held-out decisions and matched timings; render the manuscript figure."""
import csv
import gzip
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

out = Path('results/test42')
groups = defaultdict(list)
with gzip.open(out/'pairs.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        groups[r['target'],r['scale']].append(r)
timings = defaultdict(list)
lengths = {}
with (out/'timings.csv').open() as f:
    for r in csv.DictReader(f):
        timings[r['target'],float(r['tau']),r['strategy']].append(float(r['seconds']))
        lengths[r['target']] = int(r['L'])
overall = defaultdict(list)
plot = []
with (out/'targets.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow('target L scale tau pairs common_accept pair_reject triple_only_reject refined_accept unresolved within_fast between_fast'.split())
    for (t,scale), rows in sorted(groups.items()):
        common,upper,tri,ref,within = np.array([[float(r[k]) for r in rows] for k in
                                            ('common','match','triplet','refined','within')])
        within = within.astype(bool)
        for tau in [.5,.8,.9]:
            ac,rc = common>=tau,upper<tau
            fast = ac|rc
            extra = (~fast)&(tri<tau)
            late = (~fast)&(ref>=tau)
            counts = [len(rows),ac.sum(),rc.sum(),extra.sum(),late.sum(),(~(fast|late)).sum(),
                      fast[within].sum(),fast[~within].sum()]
            w.writerow([t,lengths[t],scale,tau,*counts])
            overall[scale,tau].append(counts)
            if tau==.8 and scale=='rna':
                med = lambda method: np.median(timings[t,tau,method])
                plot.append([lengths[t],ac.mean(),rc.mean(),med('fit_first')/med('screen_first'),t])
for key, values in sorted(overall.items()):
    print(key,np.sum(values,axis=0))
for tau in [.5,.8,.9]:
    tab = np.array([[np.median(timings[t,tau,m]) for m in
                     ('exhaustive','fit_first','screen_first')] for t in sorted(lengths)])
    ratios=tab[:,:2]/tab[:,2,None]
    print(tau,'sum(s)',tab.sum(axis=0),'ratios median',np.median(ratios,axis=0),
          'wins', (ratios>1).sum(axis=0),'range vs fit',np.percentile(ratios[:,1],[0,25,75,100]))
print('extremes vs fit',sorted(plot,key=lambda x:x[3])[:2],sorted(plot,key=lambda x:x[3])[-2:])
font_path = subprocess.check_output(['fc-match','-f','%{file}','BIZ UDMincho'],text=True)
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = ['STIXGeneral', font_manager.FontProperties(fname=font_path).get_name()]
plt.rcParams['pdf.fonttype'] = 42
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter, ScalarFormatter
length,ac,rc,ratio,_ = zip(*plot)
fig, axes = plt.subplots(1,2,figsize=(8.1,3.05),layout='constrained')
ax,bx = axes
ax.scatter(length,ac,s=19,color='#156080',label='共通座標で受理')
ax.scatter(length,rc,s=22,facecolors='none',edgecolors='#a44e21',marker='s',label='二点上界で棄却')
ax.set(ylabel='標的内の全ペアに占める割合',ylim=(-.05,1.05))
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.legend(fontsize=8,frameon=False,loc='upper left',bbox_to_anchor=(0,1.22),ncol=2)
bx.scatter(length,ratio,color='#156080',s=19)
bx.axhline(1,color='0.45',lw=1)
bx.set(ylabel='重ね合わせ先行／境界先行（時間比）',yscale='log')
bx.yaxis.set_major_locator(FixedLocator([1,2,4,8]))
bx.yaxis.set_major_formatter(ScalarFormatter())
bx.yaxis.set_minor_formatter(NullFormatter())
for label,axis in zip('AB',axes):
    axis.set_xlabel('RNA長（残基数）')
    axis.set_xscale('log')
    axis.set_xticks([10,20,50,100], labels=['10','20','50','100'])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_title(label,loc='left',weight='bold',pad=21)
    axis.spines[['top','right']].set_visible(False)
fig.savefig('paper/archive/test42.pdf')

# Directory-mode US-align amortizes process startup across a complete target.
# Compare the sums of per-target median times with the matching hybrid run.
with (out/'usalign_summary.csv').open('w') as summary:
    writer = csv.writer(summary)
    writer.writerow('input targets full_seconds hybrid_seconds total_speedup median_target_speedup faster_targets deferred disagreements'.split())
    for name,pattern in [('cached','usalign_times*.csv'),('cif','usalign_cif_r*.csv')]:
        measures = defaultdict(list)
        counts = {}
        for timing_file in sorted(out.glob(pattern)):
            with timing_file.open() as f:
                for row in csv.DictReader(f):
                    measures[row['target']].append([float(row['full_s']),float(row['hybrid_s'])])
                    counts[row['target']] = int(row['deferred']),int(row['disagreements'])
        if set(measures)!=set(lengths) or any(len(v)!=3 for v in measures.values()):
            raise ValueError(f'incomplete US-align repetition for {name}')
        full,hybrid = np.array([np.median(v,axis=0) for v in measures.values()]).T
        writer.writerow([name,len(full),full.sum(),hybrid.sum(),full.sum()/hybrid.sum(),
                         np.median(full/hybrid),int(sum(full>hybrid)),*np.sum(list(counts.values()),axis=0)])
