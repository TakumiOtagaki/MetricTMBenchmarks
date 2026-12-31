"""Paper figures from the 42-target pair records. Run from the repository root."""
import csv
import gzip
from statistics import median
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt

DATA = Path('results/test42')
BLUE, RED, INK = '#164c88', '#ad4217', '#152134'


def records(name):
    with gzip.open(DATA / name, 'rt') as f:
        return {(r['target'], int(r['i']), int(r['j'])): r for r in csv.DictReader(f)
                if r.get('scale', 'rna') == 'rna'}


def scores(pairs):
    us = records('usalign_pairs.csv.gz')
    rows = {k: (float(us[k]['usalign']), float(v['refined'])) for k, v in pairs.items()
            if float(us[k]['usalign']) < .8 <= float(v['refined'])}
    key = ('1HS1', 10, 11)
    assert len(rows) == 32 and min(rows, key=rows.get) == key
    i, u, r = np.loadtxt(DATA / '1hs1-sites.csv', skiprows=1, delimiter=',').T
    np.testing.assert_allclose((u.mean(), r.mean()), rows[key], atol=1e-6)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.45), gridspec_kw={'width_ratios':[1.27,1]})
    fig.subplots_adjust(left=.072, right=.965, bottom=.20, top=.83, wspace=.36)
    a.set_title('A   Two placements of the same 1HS1 pair', loc='left')
    a.vlines(i, u, r, color='#999999', lw=1.3)
    a.scatter(i, u, color=RED, marker='x', label='US-align (mean 0.7451)', s=24)
    a.scatter(i, r, color=BLUE, label='Reweighted Kabsch (mean 0.8032)', s=17)
    a.legend(loc='lower left', bbox_to_anchor=(-.015,.08), fontsize=7.4, frameon=False, handletextpad=.2)
    a.set(xticks=i, xlabel='Nucleotide position', ylim=(0,1.04), ylabel='Contribution before averaging')
    b.set_title('B   All 32 pairs crossing 0.8', loc='left')
    b.scatter(*np.array(list(rows.values())).T, s=19, c=BLUE, alpha=.8)
    b.scatter(*rows[key], s=45, c=RED, marker='D')
    b.annotate('1HS1 pair in A', xy=rows[key], xytext=(.746,.817),
               arrowprops={'arrowstyle':'-', 'color':INK}, fontsize=8)
    b.set(xlabel='US-align TM-score', ylabel='Reweighted Kabsch TM-score',
          xlim=(.738,.802), xticks=[.74,.76,.78,.8])
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(length=2)
    fig.savefig('paper/placements.pdf')
    plt.close(fig)


def decisions(pairs):
    EXCLUDED, OPEN = '#E1A16A', '#E2E4E6'
    n = len(pairs)
    accepted = {k for k,v in pairs.items() if float(v['refined']) >= .8}
    rejected = {k for k,v in pairs.items() if float(v['match']) < .8}
    with open('results/resolve42/pairs.csv') as f:
        closed = {(v['target'], int(v['i']), int(v['j'])) for v in csv.DictReader(f)
                  if v['decision'] == 'R'}
    assert len(accepted) == 982 and len(closed) == 4432
    assert len(accepted) + len(rejected) + len(closed) == n == 18270
    assert accepted | rejected | closed == set(pairs)
    with (DATA / 'kabsch_table.csv').open() as f:
        runs = list(csv.DictReader(f))
    def seconds(method):
        return sum(median(float(r['elapsed_s']) for r in runs
                          if r['method']==method and r['target']==target)
                   for target in sorted({r['target'] for r in runs}))
    with open('results/resolve42/time.csv') as f:
        extra = sum(float(r['elapsed_s']) for r in csv.DictReader(f))
    us = records('usalign_pairs.csv.gz')
    hits = {k for k, row in us.items() if float(row['usalign']) >= .8}
    assert us.keys() == pairs.keys() and hits <= accepted and len(hits) == 950
    with gzip.open('results/extended_study/test42_oracle.pairs.csv.gz', 'rt') as f:
        labels = {(r['target'], int(r['i']), int(r['j'])): r['decision']
                  for r in csv.DictReader(f)}
    assert labels.keys() == pairs.keys()
    assert all(labels[k] == ('A' if k in accepted else 'R') for k in labels)
    timings = {}
    for i in range(3):
        with (DATA / f'usalign_cif_r{i}.csv').open() as f:
            for r in csv.DictReader(f):
                timings.setdefault(r['target'], []).append(float(r['full_s']))
    assert set(timings) == {k[0] for k in pairs} and all(len(v) == 3 for v in timings.values())
    us_time = sum(map(median, timings.values()))
    rows = [('All-pairs US-align', us_time, len(hits), 0),
            ('All-pairs reweighted Kabsch', seconds('all'), len(accepted), 0),
            ('MetricTM with screening', seconds('screened'), len(accepted), len(rejected)),
            ('   + further verification', extra, len(accepted), len(rejected | closed))]
    fig, ax = plt.subplots(figsize=(7.1, 1.93))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.99)
    ax.set(xlim=(0,100), ylim=(0,100))
    ax.axis('off')
    for x, heading in [(0,'Calculation'), (31,'Elapsed'), (45,'Found'), (59,'Excluded'), (73,'Open'), (90,'18,270 pairs')]:
        ax.text(x,90,heading,fontsize=9.5,fontweight='bold',ha='left' if x==0 else 'center')
    for row,(method,t,na,nr) in enumerate(rows):
        y = 75-row*20
        ax.text(0,y,method,va='center')
        ax.text(31,y,('+' if row==3 else '')+f'{t:.2f} s',ha='center',va='center')
        start = 81
        for x,count,col in zip([45,59,73],[na,nr,n-na-nr],[BLUE,EXCLUDED,OPEN]):
            ax.text(x,y,f'{count:,}',ha='center',va='center',color=INK)
            width = 18*count/n
            ax.barh(y,width,left=start,height=13,color=col)
            start += width
    ax.plot([0,99],[45,45],lw=.65,color='#929fac')
    for x,col in zip([39.5,51.5,67.5],[BLUE,EXCLUDED,OPEN]):
        ax.barh(92,1.65,left=x,height=6,color=col)
    fig.savefig('paper/decision-times.pdf')
    plt.close(fig)
    fig, flow = plt.subplots(figsize=(7.05,2.56))
    fig.subplots_adjust(left=.006,right=.994,bottom=.01,top=.995)
    flow.set(xlim=(0,100), ylim=(0,100))
    flow.axis('off')
    def arrow(x, y, x2, y2):
        flow.annotate('', (x2, y2), (x, y), arrowprops=dict(arrowstyle='->', color=INK, lw=.8))
    def box(x, y, w, h, txt, fc='white', color=INK):
        flow.add_patch(plt.Rectangle((x,y),w,h,facecolor=fc,edgecolor='#8192a4',lw=.7))
        flow.text(x+w/2, y+h/2, txt,ha='center',va='center',color=color,fontsize=9)
    flow.text(1, 95, 'Which RNA model pairs can reach a TM-score of 0.8?', fontsize=10, fontweight='bold')
    flow.text(99, 95, r'18,270 pairs,  $\tau=0.8$', ha='right', fontsize=9)
    shared = {k for k,v in pairs.items() if float(v['common'])>=.8}
    assert n == 18270 and len(shared) == 904 and shared <= accepted
    assert len(accepted - shared) == 78 and len(rejected) == 12856
    survivors = set(pairs) - shared - rejected
    initial = {k for k in survivors if float(pairs[k]['kabsch']) >= .8}
    assert len(initial) == 6 and initial <= accepted
    assert len((accepted & survivors) - initial) == 72
    box(1, 74, 54, 16, r'Shared superposition      $S_{\mathrm{shared}} \geq \tau$ ?')
    box(1, 50, 54, 16, r'Internal distances    $\min_M U_M=1-\frac{1}{L}\max_M\sum_{(i,j)\in M} w(s_{ij})<\tau$ ?')
    box(1, 26, 54, 16, r'Pairwise Kabsch, then reweight if needed     $\max_{0\leq k\leq m} S_{g_k} \geq \tau$ ?')
    for y,txt,fc,fg in [(74,'Accept  904',BLUE,'white'),(50,'Reject  12,856',EXCLUDED,INK),
                        (26,'Accept  78',BLUE,'white')]:
        box(73,y,26,16,txt,fc,fg)
        arrow(55,y+8,73,y+8)
        flow.text(64,y+9,'Yes',ha='center',va='bottom',fontsize=8)
    for y,num in [(74,'17,366'),(50,'4,510'),(26,'4,432')]:
        arrow(28,y,28,y-8)
        flow.text(30,y-4,'No   '+num,va='center',fontsize=8)
    flow.plot([56,99],[22,22],ls='--',lw=.75,color='#8192a4')
    flow.text(1,22,'End of timing in Table 1', fontsize=8.5, va='center', color=INK)
    box(1,1,54,16,r'Can we prove that no superposition reaches 0.8?   (Table S2)')
    arrow(55,9,73,9)
    box(73,1,26,16,'Reject  4,432', EXCLUDED, INK)
    flow.text(64,10.4,'Yes', ha='center',va='bottom',fontsize=8)
    fig.savefig('paper/decisions.pdf')


if __name__ == '__main__':
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'axes.titlesize':10,'pdf.fonttype':42,'mathtext.fontset':'stix'})
    data = records('pairs.csv.gz')
    scores(data)
    decisions(data)
