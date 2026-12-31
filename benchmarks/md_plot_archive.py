"""Plot exact threshold counts and certified score intervals for the GCAA archive."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(folder,name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


def plot(folder,output):
    stages=rows(folder,'integer_screen.csv')
    labels=rows(folder,'residual_decisions.csv')
    at={r['decision']:int(r['entire_integer_roster']) for r in labels}
    spans=rows(folder,'score_brackets.csv')
    lo=lambda r:int(r['lower_num'])/int(r['lower_den'])
    hi=lambda r:int(r['upper_num'])/int(r['upper_den'])
    spans.sort(key=lo,reverse=True)
    names=['All frame pairs','Eight matchings','Fractional matching','Trimmed subsets and flow','Rigid-motion cover']
    counts=[int(stages[0]['pairs']),int(stages[0]['remaining']),int(stages[1]['remaining']),
            sum(at[k] for k in ('prior_pose','new_pose','pending')),len(spans)]
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':10,'pdf.fonttype':42,
                         'axes.spines.right':False,'axes.spines.top':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(9.2,4),constrained_layout=True,gridspec_kw={'width_ratios':[1,1.1]})
    y=np.arange(len(counts))
    a.plot(counts,y,'-',color='#777777',lw=1)
    a.scatter(counts,y,color='#0072B2',s=28,zorder=3)
    for k,value in enumerate(counts):
        left=k==0
        a.annotate(f'{value:,}',(value,k),xytext=(-5 if left else 7,10 if left else 4),
                   textcoords='offset points',ha='right' if left else 'left',va='center')
    a.set_xscale('log')
    a.set_xlim(5,1.6e9)
    a.set_yticks(y,names)
    a.set_ylim(4.55,-.55)
    a.set_xlabel('Pairs remaining after exclusions (log scale)')
    a.set_title('A   Remaining pairs',loc='left')
    a.set_xticks([10,1000,100000,10000000,1000000000],['10',r'$10^3$',r'$10^5$',r'$10^7$',r'$10^9$'])
    for k,r in enumerate(spans):
        color='#C25C00' if k==0 else '#235A7C'
        b.plot([lo(r),hi(r)],[k,k],color=color,lw=1.5)
        b.plot(lo(r),k,'o',color=color,markersize=3.5)
        b.plot(hi(r),k,'|',color=color,markersize=7)
    b.set_yticks(range(len(spans)),[f"{int(r['frame1']):,} / {int(r['frame2']):,}" for r in spans])
    b.set_ylim(len(spans)-.45,-.55)
    b.set_xlim(.798,.839)
    b.set_xticks([.80,.81,.82,.83])
    b.set_xlabel('Optimal fixed-correspondence TM-score')
    b.set_title('B   Intervals for the 13 qualifying pairs',loc='left')
    for ax in (a,b):ax.tick_params(direction='out',length=3)
    fig.savefig(output)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    plot(args.directory,args.output)
