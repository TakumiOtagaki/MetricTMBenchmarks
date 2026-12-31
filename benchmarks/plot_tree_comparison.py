"""Compare complete-linkage memberships and directly timed RNA tree cuts."""
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, fcluster
from benchmarks.long_rna_cluster_cuts import UNIT


def main():
    folder = Path('results/adk-tree-comparison')
    with gzip.open(folder/'pair-scores.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    ref=linkage([np.sqrt(1-float(r['kabsch5'])) for r in rows],method='complete')
    upper=np.loadtxt('results/long-rna-cluster-cuts/adk-tree.csv',delimiter=',',skiprows=1)
    upper[:,2] /= UNIT
    k,p=[fcluster(z,np.sqrt(.2),criterion='distance') for z in (ref,upper)]
    i,j=np.triu_indices(len(k),1)
    good=np.array([int(r['true80']) for r in rows])
    im=np.zeros((len(k),len(k)),int)
    im[i,j]=np.where(k[i]==k[j],2,good)
    im[j,i]=np.where(p[i]==p[j],3,good)
    np.fill_diagonal(im,4)
    palette=['#ffffff','#e2e2e2','#12635b','#b55b23','#5c5c5c']
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(8.4,4.3),gridspec_kw={'width_ratios':[1.16,1]})
    fig.subplots_adjust(left=.075,right=.98,top=.88,bottom=.26,wspace=.39)
    ax=axes[0]
    ax.imshow(im,origin='lower',interpolation='nearest',cmap=ListedColormap(palette),vmin=0,vmax=4)
    ax.set(xlabel='Frame index',ylabel='Frame index',xticks=[0,25,50,75,97],yticks=[0,25,50,75,97])
    ax.set_title('A   AdK group membership',loc='left')
    ax.legend(handles=[Patch(color=palette[2],label='Same group, verified tree (below diagonal)'),
                       Patch(color=palette[3],label='Same group, 4 pivots (above diagonal)'),
                       Patch(color=palette[1],label='Similar frames placed in different groups')],
              loc='upper left',bbox_to_anchor=(-.19,-.21),frameon=False,fontsize=8)
    ax=axes[1]
    rows={}
    for file in sorted(Path('results/tree-controls').glob('7*-cut.csv')):
        with file.open() as f:
            for r in csv.DictReader(f):
                rows.setdefault(r['target'],{})[r['mode']]=float(r['cpu_s'])
    xx=np.arange(len(rows))
    for shift,mode,color,label in ((-.19,'all','#666666','All pairs'),(.19,'screen','#12635b','Screened')):
        ax.bar(xx+shift,[r[mode] for r in rows.values()],.36,color=color,label=label)
    ax.set(yscale='log',ylabel='CPU time (s, log scale)',xticks=xx,xticklabels=list(rows),ylim=(.5,100))
    ax.set_title('B   RNA tree through TM-score 0.8',loc='left')
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,-.21),ncol=2,fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    for suffix in ('pdf','png'):
        fig.savefig(folder/('trees.'+suffix),dpi=200,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


if __name__=='__main__':
    main()
