"""Plot the membership and simultaneous C3' dispersion of all largest R2454 groups."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.md_verify_quartet import place


def run(source,folder):
    with np.load(source) as z:
        ids=list(z['model_id']);raw=z['raw_decimal'];units=z['raw_unit']
    groups=[];dispersion=[]
    for k in (1,2,3):
        path=folder/f'septet_{k}'
        group=json.loads((path/'members.json').read_text())['members']
        with (path/'optimized_common_poses.csv').open() as f:
            rows={int(r['archive_id']):r for r in csv.DictReader(f)}
        if set(group)!=set(rows):raise ValueError('Membership and pose files differ')
        models=[]
        for member in group:
            ix=ids.index(member)
            coords=[[Fraction(int(c),int(units[ix])) for c in xyz] for xyz in raw[ix]]
            models.append(place(rows[member],coords).astype(float))
        arr=np.stack(models)
        rms=np.sqrt(np.square(arr-arr.mean(axis=0)).sum(axis=-1).mean(axis=0))
        dispersion.append(rms);groups.append(group)
    with (folder/'residue_dispersion.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['residue','group_1_rms_A','group_2_rms_A','group_3_rms_A'])
        w.writerows((r+1,*[f'{a[r]:.6f}' for a in dispersion]) for r in range(22))
    plot(folder, groups, dispersion)


def plot_saved(folder):
    groups = [json.loads((folder/f'septet_{i}/members.json').read_text())['members']
              for i in (1,2,3)]
    rms = np.loadtxt(folder/'residue_dispersion.csv', delimiter=',', skiprows=1)
    assert rms.shape == (22,4)
    plot(folder, groups, rms[:,1:].T)


def plot(folder, groups, dispersion):
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':12,'pdf.fonttype':42, 'axes.spines.top':False,'axes.spines.right':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(8.35,3.15),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(left=.115,right=.98,bottom=.23,top=.83,wspace=.36)
    core=sorted(set.intersection(*(set(g) for g in groups)))
    members=core+sorted(set.union(*(set(g) for g in groups))-set(core))
    colors=['#15556a','#bb642f','#615084']
    for k,group in enumerate(groups):
        keep=[j for j,a in enumerate(members) if a in group]
        left.scatter(keep,[3-k]*len(keep),s=49,color=colors[k],zorder=3)
    left.set(xlim=(-.55,len(members)-.45),ylim=(.55,3.45),yticks=[3,2,1],yticklabels=['Group 1','Group 2','Group 3'],xticks=range(len(members)),xticklabels=members,xlabel='Archive Model_ID')
    left.tick_params(axis='x',rotation=65,labelsize=10)
    left.axvline(len(core)-.5,color='0.65',lw=.8)
    left.grid(axis='y',color='.88',zorder=0)
    left.set_title(r'Largest groups at $T^*\geq 0.80$',loc='left',fontsize=13)
    for k,r in enumerate(dispersion):
        right.plot(np.arange(1,23),r,color=colors[k],marker=['o','s','^'][k],ms=3.1,lw=1.1,label=f'Group {k+1}')
    right.set(xlabel='Residue',ylabel='RMS distance from mean C3′ (Å)',xlim=(.7,22.3),ylim=(0,max(max(r) for r in dispersion)*1.14),xticks=[1,5,10,15,20,22])
    right.set_title('Spread within each common frame',loc='left',fontsize=13)
    right.legend(frameon=False,fontsize=9,loc='upper left',ncol=1,handlelength=1.4,borderpad=0)
    left.text(-.26,1.1,'A',transform=left.transAxes,fontweight='bold',fontsize=15)
    right.text(-.21,1.1,'B',transform=right.transAxes,fontweight='bold',fontsize=15)
    fig.savefig(folder/'maximum_groups.pdf')
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('folder',type=Path)
    a=ap.parse_args();run(a.source,a.folder)
