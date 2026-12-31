"""Draw Figure 4 from the long-RNA prediction and experimental pools."""
import csv
from itertools import combinations
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/long-rna-trees'
BLUE, INK = '#164c88', '#152134'


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    plt.rcParams.update({'font.family':'STIXGeneral', 'font.size':9.5,
                         'mathtext.fontset':'stix', 'pdf.fonttype':42, 'text.color':INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.21))
    fig.subplots_adjust(left=.008, right=.992, bottom=.01, top=.99, wspace=.08)
    for ax in (left, right):
        ax.set(xlim=(0,100), ylim=(0,100))
        ax.axis('off')
    left.text(0,93,'A   Rejection before superposition', weight='bold', fontsize=10.5)
    rows = records(ROOT / 'results/review-1221/exclusions.csv')
    total = sum(int(r['pairs']) for r in rows if r['tau_percent']=='80')
    left.text(0,82, '57,380 pairs of predictions across 5 RNA sequences')
    left.text(0,71, r'Pairs proved to have $T^* < \tau$ (%)',fontsize=9)
    curve = left.inset_axes([.135,.215,.79,.39])
    xs = [60,65,70,75,80]
    ys = []
    for pct in xs:
        pool = [r for r in rows if int(r['tau_percent'])==pct]
        assert {r['target'] for r in pool} == {'7PTK','7PTL','7PTQ','7PTS','7QDU'}
        assert len(pool)==5 and all(int(r['pairs']) == comb(152,2) for r in pool)
        ys.append(sum(int(r['excluded']) for r in pool)*100/total)
    curve.set(xlim=(58,82),ylim=(0,105),yticks=[0,50,100],xticks=xs)
    curve.set_xticklabels([f'{x/100:.2f}' for x in xs])
    curve.tick_params(labelsize=8.5, length=2, pad=2)
    curve.spines[['right','top']].set_visible(False)
    curve.grid(axis='y',color='#dce1e6',lw=.6)
    curve.plot(xs,ys,'o-',color='#b85216',lw=1.4,ms=4)
    for x,y in zip(xs,ys):
        curve.annotate(f'{y:.1f}',(x,y),xytext=(0,-11),textcoords='offset points',
                       ha='center',weight='bold',fontsize=8.5)
    left.text(52,2,r'TM-score threshold $\tau$',ha='center',fontsize=9.5)
    right.text(0,93,'B   Comparing experimental RNA structures',weight='bold',fontsize=10.5)
    pool = records(DATA/'RNA3DB-2915-cuts.csv')[0]
    n = int(pool['models'])
    cert = records(DATA/'RNA3DB-2915-certificate.csv')[0]
    assert cert['mode']=='pivots-1' and int(cert['distinct_pairs'])==n-1
    assert int(cert['min_score_lower_num'])*100 >= 95*int(cert['min_score_lower_den'])
    right.text(0,82,f'{n} PDB entries for the same ribosomal RNA')
    pairs = list(combinations(range(n), 2))
    ref = {int(r['row']): int(r['distance_upper_1e7'])
           for r in records(DATA/'RNA3DB-2915-references.csv') if int(r['reference_row']) == 0}
    assert set(ref) == set(range(n)) and ref[0] == 0
    assert len(pairs) == comb(n, 2)
    assert max(ref[i]+ref[j] for i,j in pairs)**2 * 20 <= 10**14
    # Show a subset of the same rows in every column. Alternate endpoints
    # so every row participates on the right without counting a pair twice.
    shown = [1, 2, 3, 0, 4, 5, 6]
    heights = dict(zip(shown, np.linspace(66, 32, len(shown))))
    direct = [(0, j) for j in shown if j != 0]
    all_shown = [(i, j) if (i+j)%2 else (j, i)
                 for i, j in combinations(sorted(shown), 2)]
    for x, edges in [(20, direct), (80, all_shown)]:
        x0, x1 = x-11, x+11
        line_color = '#68727B' if edges is direct else BLUE
        segments = [[(x0, heights[i]), (x1, heights[j])] for i, j in edges]
        right.add_collection(LineCollection(segments, colors=line_color, linewidths=.65,
                                             alpha=.78))
        # Lines cut off at the top and bottom lead to omitted structures.
        extensions = []
        for sign in (-1, 1):
            end = 49 + sign*25
            if edges is direct:
                extensions.extend([[(x0, heights[0]), (x0+dx, end)] for dx in (12, 18)])
            else:
                for side, dx in [(x0, 1), (x1, -1)]:
                    extensions.append([(side, 49+sign*17), (side+dx*7, end)])
                    extensions.append([(side, 49+sign*34/3), (side+dx*14, end)])
        right.add_collection(LineCollection(extensions, colors=line_color, linewidths=.65,
                                             alpha=.55))
        for side in (x0, x1):
            right.scatter([side]*len(shown), list(heights.values()), s=17,
                          color=INK, linewidths=0, zorder=3)
            for y in (73, 25):
                right.scatter([side]*3, [y-1.6, y, y+1.6], s=1.8,
                              color=INK, linewidths=0)
        right.scatter(x0, heights[0], s=26, marker='s', color=INK, zorder=4)
    right.annotate('',(66,46),(34,46),arrowprops=dict(arrowstyle='->',lw=1,color=INK))
    right.text(50,50,'Triangle\ninequality',ha='center',linespacing=1,fontsize=9)
    right.text(20,13,f'{n-1} superpositions',ha='center',weight='bold')
    pair_count = f'{len(pairs):,}'.replace(',', '{,}')
    right.text(80,15,rf'$\binom{{{n}}}{{2}} = {pair_count}$ pairs',ha='center',va='center',fontsize=10)
    right.text(50,3,r'All 1,128 pairs satisfy $T^*\geq 0.95$ without further superposition.',
               ha='center',color=INK)
    fig.savefig(ROOT/'paper/long-pools.pdf')


if __name__ == '__main__':
    main()
