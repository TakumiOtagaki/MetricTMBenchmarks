"""Draw feasible collinear placements and their two-site TM-scores."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "STIXGeneral", 'pdf.fonttype': 42, 'font.size': 10, 'mathtext.fontset': 'stix'})
fig, (geometry, score) = plt.subplots(1, 2, figsize=(6.3, 2.36),
                                      layout='constrained', width_ratios=(.86, 1.14))
ink, blue = '#293541', '#146680'
geometry.set(xlim=(-.65, 5.35), ylim=(-.9, 1.95))
geometry.axis('off')
for y, ends, label, color, marker in [(1, (0, 5), 'Y', ink, 's'),
                                       (0, (1, 3.5), 'gX', blue, 'o')]:
    geometry.plot(ends, [y, y], lw=2, marker=marker, color=color)
    geometry.text(-.4, y, '$'+label+'$', ha='right', va='center')
for x, stop in [(0,1),(1,0),(3.5,0),(5,1)]:
    geometry.plot([x,x],[stop,.48],color='.55',ls=':',lw=.8)
for a,b,label in [(0,1,'du'),(3.5,5,'dv')]:
    geometry.annotate('', xy=(a,.48),xytext=(b,.48),
                      arrowprops=dict(arrowstyle='<->',shrinkA=0,shrinkB=0,lw=.85))
    geometry.text((a+b)/2,.58,'$'+label+'$',ha='center')
geometry.text(2.5,-.52,r'$u+v=\Delta/d$',ha='center',fontsize=13)
geometry.text(.02,.96,'A',transform=geometry.transAxes,weight='bold')
score.text(.02,.96,'B',transform=score.transAxes,weight='bold',va='top')
x=np.linspace(0,1,501)
for s,color,ls in [(1,blue,'-'),(2,ink,'--')]:
    def mean_score(t):
        return (1/(1+(s*t)**2)+1/(1+(s*(1-t))**2))/2
    score.plot(x,mean_score(x),color=color,ls=ls)
    peaks=[.5] if s==1 else [(1+sign*np.sqrt(2*np.sqrt(2)-2))/2 for sign in (-1,1)]
    score.scatter(peaks,[mean_score(t) for t in peaks],color=color,s=16,zorder=3)
    score.text(.70,mean_score(.70)+(.016 if s==1 else .038),'$s='+str(s)+'$',color=color)
score.set(xlim=(-.025,1.025),ylim=(.46,.87),xticks=[0,.5,1],yticks=[.5,.6,.7,.8],
          xlabel=r'First endpoint’s share of the gap, $u/s$',
          ylabel='Two-residue TM-score')
score.spines[['top','right']].set_visible(False)
fig.savefig(Path(__file__).resolve().parents[1]/'paper/archive/two-site.pdf')
