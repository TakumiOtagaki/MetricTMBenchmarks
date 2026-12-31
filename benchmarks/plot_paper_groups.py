"""Show the R2454 three-model example and the overlapping maximum cliques."""
import csv
import gzip
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reports/followup/md/R2454/full_graph'


def main():
    with gzip.open(DATA/'archive_positive_pairs.csv.gz','rt') as stream:
        edges = {(int(r['archive_i']),int(r['archive_j'])) for r in csv.DictReader(stream)}
    with (DATA/'maximum_confirmed_groups.csv').open() as stream:
        groups = [set(map(int,r['members'].split())) for r in csv.DictReader(stream)]
    assert len(edges)==7067 and len(groups)==3
    assert all(len(g)==7 and set(combinations(sorted(g),2))<=edges for g in groups)
    assert groups[0]^groups[1]=={4724,7464} and 487 in set.intersection(*groups)
    assert (4724,7464) not in edges
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'pdf.fonttype':42,
                         'mathtext.fontset':'stix'})
    def lower(group, i, j):
        path = DATA/f'septet_{group}'/'optimized_common_scores.csv'
        with path.open() as stream:
            r = next(row for row in csv.DictReader(stream)
                     if (row['archive_i'],row['archive_j']) == (str(i),str(j)))
        return int(r['score_floor'])*1000//int(r['denominator'])/1000
    assert (4724,5669) in edges
    assert lower(1,487,4724)==.825 and lower(2,487,7464)==.847
    six=sorted(groups[0]&groups[1])
    assert len(six)==6 and six[0]==487
    a, b = 4724, 7464
    failed = set(combinations(sorted(groups[0] | groups[1]), 2)) - edges
    assert failed == {(a, b)}
    fig, ax = plt.subplots(figsize=(3.43, 2.91))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(0,100), ylim=(0,100))
    ax.axis('off')
    blue, ink, orange = '#206397', '#182b38', '#B64A09'

    def label(x, y, t, **kw):
        ax.text(x, y, t, va='center', ha=kw.pop('ha','center'),
                color=kw.pop('color',ink), **kw)

    def node(x, y, text):
        label(x, y, text, fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.28', fc='white', ec=ink, lw=.7))

    def base(y):
        ax.plot([12,88], [y,y], color=orange, lw=1.55, ls=(0,(4,2)))
        node(12, y, str(a))
        node(88, y, str(b))
        label(50, y, r'$T^* < 0.8$', color=orange, bbox=dict(fc='white',ec='none',pad=2))

    label(0,96,'A   Both models reach 0.8 with model 487',ha='left',
          fontsize=10,fontweight='bold')
    ax.plot([12,50,88], [63,85,63], color=blue, lw=1.2)
    ax.scatter(50,85,s=52,color=ink,edgecolor='white',linewidth=.7,zorder=3)
    label(50,90,'487',fontsize=8.5)
    for x,k,j in [(16,1,a),(84,2,b)]:
        label(x,80,rf'$T^* \geq {lower(k,487,j):.3f}$',color=blue)
    base(63)
    ax.plot([0,100],[55,55],lw=.5,color='#aab6c4')
    label(0,49,'B   Two 7-model cliques share 6 models',ha='left',
          fontsize=10,fontweight='bold')
    # Keep the two incompatible models at the base of both diagrams.
    points = dict(zip(six, [(40,41), (21,35), (9,22), (60,41), (79,35), (91,22)]))
    points.update({a:(12,7), b:(88,7)})
    for i,j in combinations(sorted(points),2):
        if (i,j) in edges:
            x,y = zip(points[i],points[j])
            ax.plot(x,y,color=blue,lw=.72,alpha=.76)
    for i in six:
        ax.scatter(*points[i],s=52,color=ink,edgecolor='white',linewidth=.7,zorder=3)
    label(36,42,'487',ha='right',fontsize=8.5)
    base(7)
    fig.savefig(ROOT/'paper/r2454-agreement.pdf')


if __name__=='__main__':
    main()
