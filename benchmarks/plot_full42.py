"""Main figures. Run from repository root after verifying the full RNA pools."""
from pathlib import Path
import csv
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter, StrMethodFormatter

BLUE, RED, INK = '#164c88', '#b84b17', '#152134'
DATA = Path('results/full42-bench')
plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'axes.titlesize':10,
                     'pdf.fonttype':42,'mathtext.fontset':'stix','text.color':INK})

def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))

def flow():
    """Decision rules for a model pair, independent of the benchmark."""
    fig,ax = plt.subplots(figsize=(7.05,2.73))
    fig.subplots_adjust(left=.005,right=.995,bottom=.01,top=.99)
    ax.set(xlim=(0,100),ylim=(0,145))
    ax.axis('off')
    def box(x,y,w,txt,fc='white',fg=INK):
        ax.add_patch(plt.Rectangle((x,y-8.5),w,17,facecolor=fc,edgecolor='#8394a6',lw=.7))
        ax.text(x+w/2,y,txt,va='center',ha='center',color=fg)
    def arrow(x,y,u,v):
        ax.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'->','color':INK,'lw':.8})
    ax.text(50,138,r'Two models of the same sequence, $X$ and $Y$     •     Can their TM-score reach $\tau$?',
            ha='center',va='center',fontsize=10)
    box(1,120,98,r'Lower bound   $B\quad\leq\quad T^*(X,Y)\quad\leq\quad U$   Upper bound',fc='#edf2f7')
    arrow(32,111.5,32,101)
    for y,label,accept in [
        (92,r'Compare through a pivot.     Is $B\geq\tau$?',True),
        (64,r'Compare inter-residue distances between models.     Is $U<\tau$?',False),
        (36,r'Apply reweighted Kabsch.     Is $B\geq\tau$?',True)]:
        box(1,y,62,label)
        arrow(63,y,75,y)
        ax.text(69,y+2,'Yes',ha='center',fontsize=8)
        if accept:
            box(75,y,24,r'Accept    $T^*\geq\tau$',BLUE,'white')
        else:
            box(75,y,24,r'Reject    $T^*<\tau$','#f0b47c')
        arrow(32,y-8.5,32,y-19.5)
        ax.text(33,y-14,'No',va='center',fontsize=8)
    box(1,8.5,98,r'If still open, refine the bounds by branch and bound or report the pair as unresolved.',fc='#edf2f7')
    fig.savefig('paper/screen42.pdf')
    plt.close(fig)

def curves(rows,polish,cert):
    assert len(rows)==len(polish)==len(cert)==42
    assert sum(int(r['U']) for r in cert)==0
    truth=sum(int(r['A']) for r in cert)
    fig,a=plt.subplots(figsize=(3.55,2.47))
    fig.subplots_adjust(left=.16,right=.976,bottom=.19,top=.875)
    a.set_title('Pairs reaching 0.8 out of 481,992',loc='left',weight='bold')
    a.axhline(truth,color=INK,ls='--',lw=1)
    a.text(9.95,truth+75,f'{truth:,} verified pairs',ha='right',fontsize=8.7)
    for src,key,color,marker,name in [(polish,'us',RED,'s','US-align'),(rows,'k',BLUE,'o','Kabsch')]:
        vals=[sum(int(r[f'{key}{k}']) for r in src) for k in range(11)]
        assert vals[-1]<=truth
        a.plot(range(11),vals,color=color,lw=1.25,marker=marker,ms=4 if key=='us' else 3,
               mfc='white' if key=='us' else color,label='Start from '+name)
        if key=='us':
            a.axhline(vals[0],color=RED,ls=':',lw=1.15)
            a.text(9.95,vals[0]+66,f'US-align alone: {vals[0]:,}',ha='right',fontsize=8.6,color=RED)
        else:
            a.text(.33,vals[0]-48,f'{vals[0]:,}',fontsize=8.6,color=color)
    a.set(xlim=(-.45,10.4),ylim=(25000,27365),xticks=range(11),yticks=np.arange(25000,27001,500),
          xlabel='Reweighted Kabsch steps')
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.legend(frameon=False,loc='lower right',fontsize=8.7)
    timing,b=plt.subplots(figsize=(4.7,2.8))
    timing.subplots_adjust(left=.16,right=.96,bottom=.19,top=.95)
    b.set_ylabel('CPU time per pair (ms)')
    data=read('reports/kabsch-scaling/scaling.csv')
    for key,color,style,name in [('US_ms',RED,'-','US-align'),('RK_serial_ms',BLUE,'--','Reweighted Kabsch (10 updates)')]:
        b.loglog([int(r['L']) for r in data],[float(r[key]) for r in data],style,
                 color=color,marker='o',ms=3,lw=1.25,label=name)
    b.set(xlabel='RNA length compared (nucleotides)',xticks=[16,32,64,128,256,512],ylim=(.06,1200))
    b.xaxis.set_major_formatter(ScalarFormatter())
    b.minorticks_off()
    b.legend(loc='upper left',frameon=False,fontsize=8.5,handlelength=1.65)
    for ax in (a,b):
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    timing.savefig('paper/length-timing.pdf')
    plt.close(timing)
    fig.savefig('paper/refinement.pdf')
    plt.close(fig)

def query_hits():
    """Use the same 1EHZ counts as Supplementary Table S7."""
    data={r['rule']: r for r in read('results/align-rna/counts.csv')
          if r['pool']=='query' and r['tau']=='0.7'}
    counts=[int(data[rule][key]) for rule in ('ordered','free')
            for key in ('frozen','alternating')]
    fig,ax=plt.subplots(figsize=(3.32,1.62))
    fig.subplots_adjust(left=.33,right=.965,top=.955,bottom=.29)
    for i,(y,c,label) in enumerate([(1.42,'#727d8b','Keep matches'),(.94,BLUE,'Reselect matches'),
                                    (.24,'#727d8b','Keep matches'),(-.24,BLUE,'Reselect matches')]):
        ax.barh(y,counts[i],height=.40,color=c)
        ax.text(14,y,label,color='white',va='center')
        ax.text(counts[i]+12,y,str(counts[i]),va='center')
    ax.set(yticks=[1.18,0],yticklabels=['Order preserved','Any order'],
           xticks=[0,200,400,600],xlim=(0,770),xlabel='Chains reaching 0.7 against 1EHZ')
    ax.tick_params(axis='y',length=0)
    ax.spines[['top','right','left']].set_visible(False)
    fig.savefig('paper/query-hits.pdf')
    plt.close(fig)


if __name__=='__main__':
    query_hits()
    rows=read(DATA/'summary.csv')
    flow()
    curves(rows,read(DATA/'polish.csv'),read('results/full42/certified-summary.csv'))
