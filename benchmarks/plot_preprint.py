"""Generate the main figure from archived per-target and per-threshold counts."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", 'pdf.fonttype': 42,'font.size': 9})
ROOT = Path(__file__).resolve().parents[1]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.85), layout='constrained')
timing = defaultdict(list)
for path in sorted((ROOT/'results/test42').glob('usalign_cif_r*.csv')):
    with path.open() as source:
        for row in csv.DictReader(source):
            timing[row['target']].append(row)
for target, rows in sorted(timing.items()):
    full, hybrid = [median(float(r[k]) for r in rows) for k in ('full_s','hybrid_s')]
    ax.scatter(100*(1-int(rows[0]['deferred'])/435), full/hybrid,
               s=19, facecolor='none', edgecolor='#236589', alpha=.82, linewidth=.85)
fastest = max(timing, key=lambda t: median(float(r['full_s']) for r in timing[t]) /
              median(float(r['hybrid_s']) for r in timing[t]))
rows = timing[fastest]
ax.annotate(fastest, (100*(1-int(rows[0]['deferred'])/435),
                     median(float(r['full_s']) for r in rows)/median(float(r['hybrid_s']) for r in rows)),
            xytext=(-7,-2),textcoords='offset points',ha='right',fontsize=8)
ax.set_yscale('log',base=2)
ax.set_yticks([0.5,1,2,4,8,16], labels=['0.5','1','2','4','8','16'])
ax.axhline(1, lw=.9, ls='--', c='#595959')
ax.set(xlabel='Pairs resolved before fitting (%)', ylabel='Runtime ratio (all pairs / screened)',
       xlim=(-2,102), title='A   RNA3D-Decoy, 42 targets')
curves = defaultdict(list)
with (ROOT/'results/scaling/screen_curve.csv').open() as source:
    for r in csv.DictReader(source):
        curves[r['target']].append((float(r['tau']),(int(r['accept']) + int(r['reject']))/499500))
for (key,label,color,style) in [('rna_puzzle_18_with_4PQV','Puzzle 18','#004f76','-'),
                                 ('rna_puzzle_21','Puzzle 21','#aa5316','--'),
                                 ('T1284','Protein T1284','#458067','-.')]:
    pts = sorted(curves[key])
    bx.plot(*zip(*pts), label=label, color=color, linestyle=style)
    bx.plot(.8, dict(pts)[.8], marker='o', color=color, markersize=4)
bx.axvline(.8, lw=.8, ls=':', c='#444444', zorder=0)
bx.set(xlabel='TM-score cutoff', ylabel='Pairs resolved before fitting',
       ylim=(-.04,1.05), title='B   1,000 models per target')
bx.yaxis.set_major_formatter(PercentFormatter(1))
bx.legend(fontsize=8,frameon=False, loc='center left', bbox_to_anchor=(0.01, 0.47))
for axis in (ax,bx):
    axis.title.set_fontsize(10)
    axis.tick_params(labelsize=8)
    axis.spines[['top','right']].set_visible(False)
fig.savefig(ROOT/'paper/archive/screening-en.pdf')
