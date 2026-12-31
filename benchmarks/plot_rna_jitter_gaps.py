"""Show how much of the half-chain gain remains after five jittered starts."""
import argparse
import csv
import gzip
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmarks.plot_rna_pose_gaps import LENGTH


def main(folder):
    groups=defaultdict(list)
    roster=set()
    with gzip.open(folder.parent/'distribution/verified-all.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            roster.add((r['target'],r['i'],r['j']))
            groups[LENGTH[r['target']],0].append(Fraction(r['gap_floor']))
    seen=defaultdict(set)
    with (folder/'pairs.csv').open() as f:
        for r in csv.DictReader(f):
            angle=int(r['degrees'])
            key=(r['target'],r['i'],r['j'])
            if key in seen[angle]:
                raise ArithmeticError('duplicate pair')
            seen[angle].add(key)
            groups[LENGTH[r['target']],angle].append(Fraction(r['half_gain_floor_vs_jitter5']))
    if set(seen)!={10,60} or any(pairs!=roster for pairs in seen.values()):
        raise ValueError('incomplete comparison')
    plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral"],"pdf.fonttype":42,"font.size":11})
    fig,axes=plt.subplots(2,3,figsize=(9.8,5.6),sharex=True,sharey=True)
    for ax,L in zip(axes.flat,sorted(set(LENGTH.values()))):
        for a,col,ls,label in [(0,"#444444","-","Full-chain start"),(10,"#0072B2","--","5 starts, up to 10°"),(60,"#BA4D08","-.","5 starts, up to 60°")]:
            gains=groups[L,a]
            sorted_pos,counts=np.unique([float(v) for v in gains if v>0],return_counts=True)
            y=np.r_[counts.sum(),counts.sum()-np.cumsum(counts),0]*100/len(gains)
            ax.step(np.r_[0,sorted_pos,.35],y,where="post",color=col,ls=ls,lw=1.5,label=label)
        ax.set_title(f"{L} residues",loc="left")
        ax.set(xlim=(0,.35),ylim=(-2,68),xticks=[0,.1,.2,.3],yticks=[0,20,40,60])
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.supxlabel("Certified gain from half-chain starts over the indicated control",y=.03)
    fig.supylabel("Pairs with a larger gain (%)",x=.015)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=(.03,.065,1,.93))
    for ext in ['pdf','png']:
        fig.savefig(folder/f'jitter-by-length.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
