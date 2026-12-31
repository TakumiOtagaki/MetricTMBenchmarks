"""Plot first-stage threshold decisions in the three 1000-model ensembles."""
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def plot():
    font = subprocess.check_output(['fc-match','-f','%{file}','BIZ UDMincho'],text=True)
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':['STIXGeneral', font_manager.FontProperties(fname=font).get_name()],
                         'pdf.fonttype':42,'font.size':9})
    blocks = defaultdict(list)
    with Path('results/scaling/screen_curve.csv').open() as f:
        for row in csv.DictReader(f):
            blocks[row['target']].append(row)
    fig,axes = plt.subplots(1,3,sharey=True,figsize=(7.0,2.65))
    titles = {'rna_puzzle_18_with_4PQV':'RNA Puzzle 18','rna_puzzle_21':'RNA Puzzle 21','T1284':'タンパク質 T1284'}
    for ax,(target,title) in zip(axes,titles.items()):
        x,yes,no,rest = np.array([[float(r[k]) for k in ('tau','accept','reject','deferred')]
                                  for r in blocks[target]]).T
        ax.stackplot(x,yes/4995,no/4995,rest/4995,
                     colors=['#367a96','#d7a35c','#e5e7e9'],labels=['受理','棄却','重ね合わせ候補'])
        ax.set_xticks([.3,.5,.8,.99], labels=['0.3','0.5','0.8','0.99'])
        ax.axvline(.8,color='#434343',lw=.8,ls='--')
        ax.set(title=title,xlim=(.3,.99),ylim=(0,100),xlabel='閾値')
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('全ペアに占める割合（%）')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1))
    fig.savefig('results/scaling/thresholds.pdf')


if __name__=='__main__':
    plot()
