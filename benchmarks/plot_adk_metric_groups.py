"""Draw a certified AdK grouping from the upper distance matrix."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram


def main():
    out=Path('results/long-rna-cluster-cuts')
    with (out/'adk-tree.csv').open() as f:
        tree=np.array([[int(x) for x in row.values()] for row in csv.DictReader(f)],dtype=float)
    tree[:,2]/=10**7
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'font.size':11,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
    result=dendrogram(tree,no_labels=True,ax=ax,link_color_func=lambda k:'#263e57',
                      above_threshold_color='#263e57')
    ticks=np.arange(0,98,8)
    ax.set_xticks(5+10*ticks, [result['leaves'][j] for j in ticks])
    ax.set_xlabel('Simulation frame (ordered by the tree)')
    ax.set_ylabel('Upper bound on within-group distance')
    for t,col in [(.8,'#AE4716'),(.9,'#00845E'),(.95,'#0072B2')]:
        h=np.sqrt(1-t)
        ax.axhline(h,c=col,ls='--',lw=.95)
        ax.text(1.008,h,f'TM-score ≥ {t:g}',transform=ax.get_yaxis_transform(),
                ha='left',va='center',fontsize=10,color=col)
    ax.spines[['top','right']].set_visible(False)
    for ext in ['pdf','png']:
        fig.savefig(out/f'adk-groups.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
