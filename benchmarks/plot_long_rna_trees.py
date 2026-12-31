"""Render the three experimental complete-linkage dendrograms on a shared scale."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram

from benchmarks.long_rna_tree_pools import OUT


def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(10,3.7),sharey=True,layout='constrained')
    scores=[1,.99,.95,.9,.8]
    for ax,length in zip(axes,(1542,2915,3396)):
        z=np.loadtxt(OUT/f'RNA3DB-{length}-tree.csv',delimiter=',',skiprows=1)
        dendrogram(z,ax=ax,no_labels=True,link_color_func=lambda _: '#214b60')
        ax.set_yticks(np.sqrt(1-np.array(scores)),[f'{v:g}' for v in scores])
        ax.set_ylim(0,max(np.sqrt(.2)*1.04,z[-1,2]*1.05))
        for v in (.99,.95,.8):
            ax.axhline(np.sqrt(1-v),color='#a65325',lw=.9,ls='--',zorder=0)
        sites=len((OUT/f'RNA3DB-{length}-sites.csv').read_text().splitlines())-1
        ax.set_title(f'{length:,} nt · {sites:,} common sites')
        ax.set_xlabel(f'{len(z)+1} PDB entries')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Lowest five-start TM-score at merge')
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'experimental-trees.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
