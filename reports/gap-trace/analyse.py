"""Check paired runs and draw the mean time and score bounds after each stage."""
from pathlib import Path
import csv
import gzip
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],
                     'mathtext.fontset':'stix','font.size':12,'pdf.fonttype':42})
STAGES=['Kabsch','8 matchings','RK10','assignment']+[f'cycle{k}' for k in range(1,7)]


def read():
    runs=[]
    for r in (1,2,3):
        with gzip.open(ROOT/f'run{r}.csv.gz','rt') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==4200
        if runs:
            for x,y in zip(runs[0],rows):
                assert all(x[k]==y[k] for k in x if k not in ('seconds','extra90_s','extra4_s'))
        runs.append(rows)
    keys=[(r['target'],int(r['i']),int(r['j'])) for r in runs[0][::10]]
    assert len(set(keys))==420 and len(set(k[0] for k in keys))==42
    for i,row in enumerate(runs[0]):
        assert (row['target'],int(row['i']),int(row['j']))==keys[i//10]
        assert row['stage']==STAGES[i%10]
    def arr(k,r=0):
        return np.array([float(row[k]) for row in runs[r]]).reshape(-1,10)
    def score(k):
        return arr(k)/1e12
    def ms(k):
        return 1000*np.median([arr(k,r) for r in range(3)],axis=0)
    B,U=score('B'),score('U')
    assert (np.diff(B)>=0).all() and (np.diff(U)<=0).all() and (B<=U).all()
    assert np.allclose(B[:,4:],np.maximum.accumulate(np.maximum(score('raw'),score('polished')),axis=1)[:,4:].clip(min=B[:,2,None]),atol=1e-12,rtol=0)
    times=ms('seconds').mean(axis=0)
    for k in ['extra90_s','extra4_s']:
        print(k,ms(k)[:,0].mean())
    with (ROOT/'stages.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('stage,mean_ms,B_mean,U_mean,gap_mean,gap_median,gap_q25,gap_q75,n_gap_le_005'.split(','))
        for j,name in enumerate(STAGES):
            gap=U[:,j]-B[:,j]
            out.writerow([name,*[round(v,7) for v in [times[j],B[:,j].mean(),U[:,j].mean(),
                         gap.mean(),*np.quantile(gap,[.5,.25,.75])]],sum(gap<=.05)])
    with (ROOT/'pairs.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('target,i,j,L,RK10,RK100,five,best_raw,raw_step,B_final,U_final'.split(','))
        for j,key in enumerate(keys):
            rows=runs[0][10*j:10*j+10]
            k=max(range(4,10),key=lambda a:int(rows[a]['raw']))
            out.writerow([*key,rows[0]['L'],B[j,2],int(rows[0]['RK100'])/1e12,int(rows[0]['five'])/1e12,
                          int(rows[k]['raw'])/1e12,k-3 if int(rows[k]['raw']) else '',B[j,-1],U[j,-1]])
    raw=score('raw').max(axis=1)
    for name,baseline in [('RK10',B[:,2]),('RK100',score('RK100')[:,0]),('five',score('five')[:,0])]:
        for kind,v in [('raw',raw),('final',B[:,-1])]:
            g=v-baseline
            print(kind,name,'mean B baseline',baseline.mean(),'gain counts .001/.01/.05/.1',
                  [int(sum(g>=cut)) for cut in [.001,.01,.05,.1]],'max',g.max(),keys[g.argmax()],
                  'losses >.01',sum(g<-.01))
    print('raw unavailable',sum(raw==0),'mean positive gain',np.maximum(0,raw-B[:,2]).mean())
    print('upper reduced',sum(U[:,-1]<U[:,3]),'gap >.1',sum(U[:,-1]-B[:,-1]>.1))
    # Cross-check the trace against the earlier independent threshold decisions.
    with gzip.open(ROOT.parents[1]/'results/full42/certified.csv.gz','rt') as ledger:
        ids=set(keys)
        truth={(r['target'],int(r['i']),int(r['j'])):r['decision'] for r in csv.DictReader(ledger)
               if (r['target'],int(r['i']),int(r['j'])) in ids}
    assert len(truth)==len(keys)
    for key,lower,upper in zip(keys,B[:,-1],U[:,-1]):
        assert lower<.8 or truth[key]=='A'
        assert upper>=.8 or truth[key]=='R'
    print('At 0.8: accept, reject, open',sum(B[:,-1]>=.8),sum(U[:,-1]<.8),
          sum((B[:,-1]<.8)&(U[:,-1]>=.8)))
    example=keys.index(('2MEQ',69,81))
    plot(ms('seconds')[example],B[example],U[example],example=True)
    return times,B.mean(axis=0),U.mean(axis=0)


def plot(t,b,u,example=False):
    ink='#192C40'
    blue='#135F99'
    orange='#AC480E'
    fig,(ax,ax2)=plt.subplots(2,1,figsize=(9.0,6.7),sharex=True)
    fig.subplots_adjust(left=.095,right=.969,bottom=.26,top=.92,hspace=.30)
    start=t[0]/2.3
    for axis,title in [(ax,'A    Remaining uncertainty in the optimal TM-score'),
                       (ax2,'B    Contributions of the upper and lower bounds')]:
        axis.set_xscale('log')
        axis.set_xlim(start,t[-1]*1.23)
        axis.set_title(title,loc='left',fontweight='bold',color=ink,pad=8)
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',color='#dae1ea',lw=.6)
        axis.set_axisbelow(True)
        for v in t[:4]:
            axis.axvline(v,ls=':',lw=.9,color='#8e9eb0',zorder=-1)
    ax.plot(t,u-b,'o-',color=ink,lw=2,ms=5)
    ax.set_ylabel(('' if example else 'Mean ')+('width' if example else 'gap')+'  $U-B$')
    ax.set_ylim(0,.89)
    for i in [0,2,3,6,9]:
        ax.annotate(f'{u[i]-b[i]:.3f}',(t[i],u[i]-b[i]),xytext=(-4 if i==9 else (13 if i==2 else 0),8),
                    textcoords='offset points',ha='center',color=ink)
    ax2.fill_between(t,b,u,color='#eef3f8')
    ax2.plot(t,u,'s-',color=orange,lw=1.9,ms=5,label='Upper bound $U$')
    ax2.plot(t,b,'o-',color=blue,lw=1.9,ms=5,label='Best attained score $B$')
    ax2.set_ylabel('Score bound' if example else 'Mean bound')
    ax2.legend(loc='upper right',frameon=False,ncol=2,fontsize=11)
    ax2.set_ylim(.15,1.09)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax2.set_xticks([.1,.3,1,3,10,30,100,300])
    ax2.set_xlim(start,t[-1]*1.23)
    ax2.set_xlabel('Cumulative wall time per pair (ms, log scale)',labelpad=3)
    # Align the strip boundaries with the observed end of each stage.
    labels=['Kabsch','8 residue\nmatchings','RK\n10','Assign' if example else 'Assignment','Score intervals + pose refinement\n6 probes']
    if not example:
        labels = ['Kabsch', 'Two-residue\nbound', 'RK\n10', 'Optimized\nweights', 'Bound residue scores and\nrefine superpositions']
    for j,(l,r,name) in enumerate(zip([start,*t[:4]],[*t[:4],t[-1]],labels)):
        ax2.fill_between([l,r],-.71,-.44,transform=ax2.get_xaxis_transform(),clip_on=False,
                         color=['#e4edf5','#f4eee7'][j%2],ec='white')
        ax2.text(np.sqrt(l*r),-.575,name,transform=ax2.get_xaxis_transform(),fontsize=9.5,
                 color=ink,ha='center',va='center')
    text=('2MEQ, models 69 and 81 (19 residues). Selected for the largest gain over five-start RK.' if example else
          '420 pairs from 42 RNA targets. Each point averages the per-pair median time of 3 runs at one stage endpoint.')
    fig.text(.095,.032,text,color=ink,fontsize=10)
    name='2MEQ' if example else 'gap'
    fig.savefig(ROOT/(name+'.pdf'))
    fig.savefig(ROOT/(name+'.png'),dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot(*read())
