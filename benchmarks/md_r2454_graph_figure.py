"""Compare connectedness in the sample and simultaneous scores in its five-model extension."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def figure(folder):
    with (folder/'qualifying_pairs.csv').open() as f:
        edges=[(int(r['archive_i']),int(r['archive_j'])) for r in csv.DictReader(f)]
    with (folder/'quartet_poses.csv').open() as f:
        core={int(r['archive_id']) for r in csv.DictReader(f)}
    with (folder/'extended_scores.csv').open() as f:
        scores={(int(r['model1']),int(r['model2'])):Fraction(int(r['exact_score_floor']),int(r['denominator']))
                for r in csv.DictReader(f) if r['model2']!='mean'}
    added={v for edge in scores for v in edge}-core
    if len(added)!=1:
        raise ValueError('Expected exactly one full-pool extension')
    new=added.pop()
    adjacent={}
    for a,b in edges:
        adjacent.setdefault(a,set()).add(b)
        adjacent.setdefault(b,set()).add(a)
    component=set(core)
    stack=list(core)
    while stack:
        more=adjacent[stack.pop()]-component
        component.update(more)
        stack.extend(more)
    links=[(a,b) for a,b in edges if a in component]
    dot='graph G { graph [start=20261206,overlap=false]; node [width=.1,height=.1,shape=point];'
    dot+=''.join(f'n{a} -- n{b};' for a,b in links)+'}'
    proc=subprocess.run(['neato','-Tplain'],input=dot,text=True,capture_output=True,check=True)
    xy={}
    for line in proc.stdout.splitlines():
        values=line.split()
        if values and values[0]=='node':
            xy[int(values[1][1:])]=(float(values[2]),float(values[3]))
    if set(xy)!=component:
        raise ArithmeticError('Incomplete component layout')
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':10,'pdf.fonttype':42})
    fig,(a,b)=plt.subplots(1,2,figsize=(7.4,3.15),layout='constrained',
                           gridspec_kw={'width_ratios':[1.,1.12]})
    blue='#006E93'; orange='#AC4B00'
    for first,second in links:
        active=first in core and second in core
        z=np.array([xy[first],xy[second]])
        a.plot(z[:,0],z[:,1],color=blue if active else '#A0A5A5',lw=1.7 if active else 1.2,zorder=1)
    for active in (False,True):
        dots=np.array([xy[k] for k in sorted(component) if (k in core)==active])
        a.scatter(*dots.T,s=42 if active else 28,c=blue if active else '#5C6264',
                  edgecolor='white',linewidth=.45,zorder=2)
    a.set_aspect('equal')
    a.set_axis_off()
    a.set_title('A   21 models in one connected component',loc='left',fontsize=11)
    a.text(.5,-.015,'Blue: the four models with all six pairs above 0.8.',
           ha='center',va='top',transform=a.transAxes,fontsize=9)
    order=[new,*sorted(core)]
    for row,i in enumerate(order):
        for col,j in enumerate(order):
            if row<=col:
                continue
            val=scores[tuple(sorted((i,j)))]
            back='#F8EBDF' if j==new else '#E7F1F3'
            b.add_patch(Rectangle((col-.5,row-.5),1,1,facecolor=back,edgecolor='white',lw=1.2))
            floored=(val.numerator*10000)//val.denominator
            b.text(col,row,f'{floored/10000:.4f}',ha='center',va='center',fontsize=9.5)
    b.set(xlim=(-.5,3.5),ylim=(4.5,.5),xticks=range(4),yticks=range(1,5),
          xticklabels=order[:4],yticklabels=order[1:])
    b.tick_params(length=0,pad=4)
    b.get_xticklabels()[0].set_color(orange)
    for spine in b.spines.values():
        spine.set_visible(False)
    b.set_title(f'B   Model {new} joins the quartet',loc='left',fontsize=11)
    b.set_xlabel('Model ID')
    b.set_ylabel('Model ID')
    b.text(.55,.9,'TM-score in one shared frame',transform=b.transAxes,ha='center',fontsize=9)
    fig.savefig(folder/'sample_and_extension.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    figure(ap.parse_args().folder)
