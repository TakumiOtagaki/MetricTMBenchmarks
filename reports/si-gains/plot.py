"""Distributions of achieved scores and within-pair differences for SI Figure S2."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyse import here, read, data

mpl.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],
                     'mathtext.fontset':'stix','font.size':9,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                     'xtick.major.size':2.4,'ytick.major.size':2.4})
v=data()
ink,blue,rust,gray='#203347','#175e91','#ae421f','#526677'
fig=plt.figure(figsize=(6.65,4.55))
a=fig.add_axes([.166,.60,.304,.315])
b=fig.add_axes([.614,.60,.366,.315])
c=fig.add_axes([.076,.167,.904,.25])
for x,y,name in [(.012,.961,'A   Attained TM-scores'),(.517,.961,'B   Additional gain with MetricTM'),(.012,.462,'C   How often did MetricTM improve on one RK start by at least 0.10?')]:
    fig.text(x,y,name,weight='bold',size=10,color=ink)
for ax in (a,b,c):
    ax.set_axisbelow(True)
    ax.grid(axis='x' if ax==a else 'y',color='#dce2e7',lw=.55)
labels=['Kabsch','US-align','RK (1 start)','US-align + RK','RK (5 starts)','MetricTM']
for y,(key,col) in enumerate(zip(['K','US','RK','US10','five','B'],[gray,gray,blue,blue,blue,rust])):
    z=v[key]
    shape=a.violinplot([z],positions=[y],vert=False,showextrema=False,widths=.83,points=200,bw_method=.12)['bodies'][0]
    shape.set_facecolor(col)
    shape.set_alpha(.37)
    shape.set_edgecolor(col)
    lo,m,hi=np.quantile(z,[.25,.5,.75])
    a.plot([lo,hi],[y,y],c=col,lw=2.1)
    a.plot(m,y,'o',ms=4,mec='white',mew=.65,color=col)
a.set(yticks=range(6),yticklabels=labels,xlim=(0,1),ylim=(5.58,-.58),xlabel='TM-score')
a.tick_params(axis='y',length=0)
a.spines['left'].set_visible(False)
for key,name,color,style in [('RK','RK (1 start)',blue,'-'),('US','US-align',rust,'--'),('five','RK (5 starts)',ink,':')]:
    diff=np.sort(v['B']-v[key])
    d=np.geomspace(.001,.4,1600)
    count=len(diff)-np.searchsorted(diff,d)
    b.plot(d,100*count/len(diff),ls=style,color=color,lw=1.6,label=name)
b.set_xscale('log')
b.set(xlim=(.001,.4),ylim=(0,90),xlabel=r'Minimum gain $x$',ylabel='Pairs gaining at least $x$ (%)',xticks=[.001,.01,.1,.4],xticklabels=['0.001','0.01','0.1','0.4'])
b.set_yticks([0,20,40,60,80])
b.legend(loc='upper right',frameon=False,fontsize=8.5,handlelength=2.2)
b.plot(.1,100*1967/18270,'o',color=blue,mec='white',mew=.5,ms=4)
b.annotate('10.8%',(.1,100*1967/18270),(.124,27),fontsize=8.6,color=blue,arrowprops=dict(arrowstyle='-',lw=.7,color=blue))
rows=read(here/'intervals.csv.gz')
ids=np.array([k[0] for k in sorted(rows)])
targets=sorted(set(ids),key=lambda t:(v['L'][ids==t][0],t))
counts=[np.sum((v['B']-v['RK'])[ids==t]>=.10) for t in targets]
assert sum(counts)==1967 and len(targets)==42
idx=np.arange(42)
c.bar(idx,np.array(counts)*100/435,width=.74,color=blue)
c.set(xlim=(-.65,41.65),ylim=(0,64),yticks=[0,20,40,60],ylabel='Pairs (%)',xticks=idx)
c.set_xticklabels(targets,fontsize=7.2,rotation=90)
for i,t in enumerate(targets):
    c.text(i,-.419,str(int(v['L'][ids==t][0])),transform=c.get_xaxis_transform(),ha='center',va='top',rotation=90,fontsize=7.2,color=gray)
c.text(-.96,-.419,'nt',transform=c.get_xaxis_transform(),ha='right',va='top',fontsize=7.4,color=gray)
fig.savefig('paper/score-distributions.pdf')
fig.savefig('paper/gains.png',dpi=165)
