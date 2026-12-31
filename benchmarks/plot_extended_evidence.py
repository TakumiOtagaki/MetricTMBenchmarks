"""Rebuild the pose-bound and consensus figures for the extension report."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_pilot import groups

DEST=Path('results/extended_study')
BLUE='#204f79'
ORANGE='#b44e24'
GREEN='#166a57'
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                     'mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})


def hard_pair(cache):
    t='1RMN';i,j=9,10
    def lookup(path):
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as f:
            return next(r for r in csv.DictReader(f) if (r['target'],int(r['i']),int(r['j']))==(t,i,j))
    pose=lookup(DEST/'remaining_poses.csv')
    bounds=lookup(DEST/'fractional/bounds.csv.gz')
    proof=lookup(DEST/'rigid_fine_taylor.csv')
    if proof['rejected']!='1':raise ValueError('missing high-precision cover proof')
    m=groups()[t]
    x,y=(np.load(cache/(m[k]['sha256']+'.npy')) for k in (i,j))
    quat=[int(pose[k]) for k in ('qx','qy','qz','qw')]
    trans=np.array([int(pose[k]) for k in ('tx','ty','tz')])/10000
    x=x@Rotation.from_quat(quat).as_matrix()+trans
    joined=np.vstack([x,y]); center=joined.mean(axis=0); _,_,axes=np.linalg.svd(joined-center,full_matrices=False)
    x=(x-center)@axes[:2].T;y=(y-center)@axes[:2].T
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.25,2.8),gridspec_kw={'width_ratios':[1,1.25]})
    fig.subplots_adjust(left=.06,right=.97,bottom=.24,top=.78,wspace=.85)
    for k in range(1,len(x),5):
        ax.plot([x[k,0],y[k,0]],[x[k,1],y[k,1]],color='.68',lw=.8,zorder=0)
    for trace,col,label in [(x,BLUE,'Model 9'),(y,ORANGE,'Model 10')]:
        ax.plot(trace[:,0],trace[:,1],color=col,lw=1.45,marker='.',ms=1.8,label=label)
    ax.set_aspect('equal');ax.axis('off')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.03),ncol=2,handlelength=1.3,columnspacing=1)
    lo=int(pose['lower_num'])/int(pose['denominator'])
    levels=[float(bounds['original_upper']),float(bounds['dense_fractional']),.8]
    for k,hi in enumerate(levels):
        bx.plot([lo,hi],[k,k],color=BLUE,lw=2.2)
        bx.plot(lo,k,'o',ms=4,color=BLUE)
        bx.plot(hi,k,'o',ms=5,mec=ORANGE,mfc='white' if k==2 else ORANGE)
    rounded=np.floor(lo*10000)/10000
    bx.text(.805,2,rf'${rounded:.4f}\,\leq\,T^*\,<\,0.8000$',va='center',fontsize=9.5)
    bx.axvline(.8,color='.45',ls='--',lw=1,zorder=0)
    bx.set_yticks(range(3),['8 matchings','All residue pairs','Rotation cover'])
    bx.set_ylim(2.4,-.5);bx.set_xlim(.793,max(levels)+.008)
    bx.set_xlabel('Optimal fixed-correspondence TM-score')
    bx.tick_params(axis='y',length=0);bx.spines['left'].set_visible(False)
    fig.text(.04,.92,'A   One feasible superposition',fontweight='bold',fontsize=12)
    fig.text(.51,.92,'B   Bounds for these two models',fontweight='bold',fontsize=12)
    fig.savefig(DEST/'hard_pair.pdf',bbox_inches='tight',pad_inches=.09);plt.close(fig)


def consensus():
    with (DEST/'casp16_consensus.csv').open() as f:
        raw=list(csv.DictReader(f))
    rows=[r for r in raw if r['stage']=='clique_queries']
    initial={r['target']:int(r['possible_size']) for r in raw if r['stage']=='pairwise'}
    exact={}
    for name in ('casp16_clique_ztp.csv','casp16_clique_large.csv'):
        with (DEST/name).open() as f:
            for r in csv.DictReader(f):
                if r['clique']!=r['possible_size']:raise ValueError('missing size proof')
                exact[r['target']]=int(r['clique'])
    if len(rows)!=7:raise ValueError('incomplete CASP consensus experiment')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.25,3.5),sharey=True)
    fig.subplots_adjust(left=.15,right=.98,top=.80,bottom=.19,wspace=.32)
    for y,r in enumerate(rows):
        lo,hi=exact[r['target']],initial[r['target']]
        ax.plot([lo,hi],[y,y],color=BLUE,lw=2);ax.plot(hi,y,'|',ms=11,color=BLUE)
        ax.plot(lo,y,'o',ms=5,color=BLUE,label='Verified group' if y==0 else None)
        a,b=float(r['pool_native_median']),float(r['selected_native_median'])
        bx.plot([a,b],[y,y],color='.62',lw=1.3)
        bx.plot(a,y,'o',ms=5,mfc='white',mec=BLUE,label='All models' if y==0 else None)
        bx.plot(b,y,'o',ms=5,color=ORANGE,label='Verified group' if y==0 else None)
    ax.set_yticks(range(len(rows)),[r['target'] for r in rows]);ax.invert_yaxis()
    ax.set_xlim(0,23);ax.set_xticks([0,5,10,15,20]);bx.set_xlim(.50,.97);bx.set_xticks([.5,.6,.7,.8,.9])
    ax.set_xlabel('Number of models');bx.set_xlabel('Published TM-score to native')
    fig.text(.05,.92,'A   Largest group',weight='bold',fontsize=12)
    fig.text(.53,.92,'B   Median model accuracy',weight='bold',fontsize=12)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([],[],color=BLUE,marker='o',linestyle='none',ms=5),Line2D([],[],color=BLUE,marker='|',linestyle='none',ms=10)],['Proved size','Initial upper bound'],loc='lower left',bbox_to_anchor=(-.04,1.02),frameon=False,ncol=2,fontsize=8,handlelength=1,columnspacing=.7)
    bx.legend(loc='lower right',bbox_to_anchor=(1.02,1.02),frameon=False,ncol=2,fontsize=9,handlelength=.9,columnspacing=.8)
    for p in (ax,bx):
        p.grid(axis='x',color='.9',lw=.6);p.set_axisbelow(True);p.tick_params(axis='y',length=0)
        p.spines['left'].set_visible(False)
    fig.savefig(DEST/'casp_consensus.pdf',bbox_inches='tight',pad_inches=.1);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path)
    a=p.parse_args();hard_pair(a.cache);consensus()
