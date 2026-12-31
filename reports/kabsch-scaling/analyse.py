"""Check measurements and regenerate tables and figures, from this directory."""
import csv
import gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from measure import targets, lengths

root = Path('../../results')
old = root/'test42'
blue, orange, ink, grey = '#155a9c','#b74c10','#182c40','#637689'
plt.rcParams.update({'font.family':'STIXGeneral','font.size':12,'axes.spines.top':False,
                     'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,
                     'axes.titleweight':'bold','axes.titlesize':14,'pdf.fonttype':42})

def read(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt') as f:
        return list(csv.DictReader(f))

def keyed(path):
    rows = read(path)
    out = {(r['target'],r['i'],r['j']):r for r in rows}
    assert len(rows)==len(out)==18270
    return out

def write(path,header,rows):
    with open(path,'w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def save(fig,name):
    fig.tight_layout(w_pad=2)
    for ext in ['pdf','png']:
        fig.savefig(name+'.'+ext,dpi=180,bbox_inches='tight')
    plt.close(fig)

def scaling():
    time = defaultdict(dict)
    scores = {}
    for t in targets:
        rows = read(t+'.csv')
        assert len(rows)==1440
        assert len({(r['i'],r['j']) for r in rows})==10
        for r in rows:
            n,m = int(r['L']),r['method']
            time[t,n,m][r['repeat']] = float(r['batch_cpu_ms'])/10
            z = scores.setdefault((t,n,r['i'],r['j']),{})
            assert z.setdefault(m,float(r['score']))==float(r['score'])
    assert len(scores)==600
    for z in scores.values():
        assert abs(z['RK1']-z['RK10'])<1e-9 and z['RK1']>=z['K']-1e-9
    assert all(len(d)==3 for d in time.values())
    methods = ['US','RK1','RK10','K']
    data = np.array([[[np.median(list(time[t,n,m].values())) for n in lengths]
                      for t in targets] for m in methods])
    med = np.median(data,axis=1)
    ratios = np.median(data[0]/data[1:3],axis=1)
    write('scaling.csv','L US_ms RK_serial_ms RK_batch_ms K_batch_ms serial_ratio batch_ratio',
          zip(lengths,*med,*ratios))
    for name,mat in zip(methods,data):
        slopes = np.polyfit(np.log(lengths[-7:]),np.log(mat[:, -7:].T),1)[0]
        print(name,'exponents over 64-512',np.round(slopes,3),'median',np.median(slopes))
    print('Full length',[(t, sum(z['US']>z['RK10'] for (p,n,i,j),z in scores.items() if t==p and n>512)) for t in targets])
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.9))
    for k,(label,color,ls) in enumerate([('US-align',orange,'-'),('Reweighted Kabsch, one pair',blue,'--'),
                                          ('Reweighted Kabsch, batches of 10',blue,'-')]):
        a.loglog(lengths,med[k],ls,marker='o',ms=4,c=color,label=label)
    a.set(ylabel='CPU time per pair (ms)',ylim=(.05,2000))
    a.set_title('A   Time at fixed residue correspondence',loc='left')
    a.legend(frameon=False,fontsize=10,loc='upper left')
    b.set_title('B   How much does batching matter?',loc='left')
    b.axhline(1,c=grey,lw=1)
    for k,(name,ls) in enumerate([('One pair at a time','--'),('Batches of 10','-')]):
        y = data[0]/data[k+1]
        b.fill_between(lengths,y.min(0),y.max(0),color=blue,alpha=.11)
        b.loglog(lengths,ratios[k],ls,c=blue,marker='o',ms=4,label=name)
    b.set(ylabel='US-align time / reweighted Kabsch time',ylim=(.2,1300))
    b.legend(frameon=False,fontsize=10,loc='upper left')
    for ax in [a,b]:
        ax.set_xticks(lengths[::2])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel('Residues in the central segment')
        ax.grid(axis='y',alpha=.18)
        ax.minorticks_off()
    save(fig,'length')

def real():
    raw = keyed('scores.csv.gz')
    us = keyed('polish.csv.gz')
    cli = keyed(old/'usalign_pairs.csv.gz')
    truth = keyed(root/'extended_study/test42_oracle.pairs.csv.gz')
    keys = sorted(raw)
    assert raw.keys()==truth.keys()==us.keys()==cli.keys()
    yes = np.array([truth[k]['decision']=='A' for k in keys])
    assert yes.sum()==982
    length = np.array([int(raw[k]['L']) for k in keys])
    target = np.array([k[0] for k in keys])
    scores = {m:np.array([float(raw[k][m]) for k in keys]) for m in ['US','0','1','2','5','10','five']}
    assert all(float(us[k]['US'])==float(raw[k]['US']) for k in keys)
    for name in ['US1','US10']:
        scores[name] = np.array([float(us[k][name]) for k in keys])
    assert (np.diff([scores[m] for m in ['0','1','2','5','10','five']],axis=0)>=-1e-9).all()
    delta = np.abs(scores['US']-[float(cli[k]['usalign']) for k in keys])
    print('CLI >0.00005',sum(delta>.00005001),'max',delta.max())
    times = defaultdict(list)
    for r in read('cpu.csv'):
        times[r['target'],r['method']].append(float(r['cpu_ms'])/1000)
    for rep in range(3):
        for r in read(old/f'usalign_cif_r{rep}.csv'):
            times[r['target'],'cli'].append(float(r['full_s']))
    for r in read(old/'kabsch_table.csv'):
        if r['method']=='all':
            times[r['target'],'cif'].append(float(r['elapsed_s']))
    assert len(times)==42*9 and all(len(v)==3 for v in times.values())
    names = sorted(set(target))
    def seconds(m):
        return np.array([np.median(times[t,m]) for t in names])
    lengths42 = np.array([length[target==t][0] for t in names])
    write('targets.csv','target L CLI_wall_s RK_wall_s US_cpu_s RK_cpu_s five_cpu_s',
          zip(names,lengths42,*(seconds(m) for m in ['cli','cif','US','10','five'])))
    print('wall',seconds('cli').sum(),seconds('cif').sum())
    summary = []
    for m,s in scores.items():
        diff = s-scores['US']
        assert not ((s>=.8)&~yes).any()
        row = [m,round(seconds(m).sum(),5) if (names[0],m) in times else '',
               sum(s>=.8),sum(diff>.001),sum(diff<-.001),np.median(diff),diff.min(),diff.max()]
        summary.append(row)
        print(*row)
    write('summary.csv','method CPU_s hits gain_gt_001 loss_gt_001 median_delta min_delta max_delta',summary)
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.9))
    ratio = seconds('cli')/seconds('cif')
    print('wall ratio range',ratio.min(),ratio.max())
    a.scatter(lengths42,ratio,c=blue,s=26,alpha=.78)
    a.axhline(1,c=grey,lw=1)
    a.set(xlabel='Full RNA length (residues)',ylabel='US-align time / reweighted Kabsch time',ylim=(0,None))
    a.set_title('A   Elapsed time including mmCIF input',loc='left')
    b.set_title('B   Which method scored higher?',loc='left')
    long = read('long.csv')
    assert len(long)==50
    for y,(m,key) in enumerate([('10','single'),('five','five')]):
        for off,diff in [(0,scores[m]-scores['US']),
                         (2.6,np.array([float(r[key])-float(r['US']) for r in long]))]:
            lo,hi = np.mean(diff<-.001),np.mean(diff>.001)
            left = 0
            for frac,color in zip([hi,1-hi-lo,lo],[blue,'#e1e7ec',orange]):
                b.barh(-y-off,100*frac,left=left,color=color,height=.76)
                b.text(left+50*frac,-y-off,f'{100*frac:.0f}%',ha='center',va='center',
                       color=ink if color=='#e1e7ec' else 'white',fontsize=10)
                left += 100*frac
    b.set_yticks([0,-1,-2.6,-3.6],['1 start','5 starts']*2)
    b.set(xlim=(0,100),ylim=(-4.2,1.1),xlabel='Share of pairs (%)')
    b.text(1,.55,'8–188 residues   (18,270 pairs)')
    b.text(1,-2.05,'544–720 residues   (50 pairs)')
    b.legend(handles=[plt.Rectangle((0,0),1,1,color=c) for c in [blue,'#e1e7ec',orange]],
             labels=['Reweighted Kabsch','Within 0.001','US-align'],loc='upper center',
             bbox_to_anchor=(.5,-.19),frameon=False,ncol=3,fontsize=10,handlelength=1,columnspacing=1)
    a.grid(axis='y',alpha=.18)
    save(fig,'models')
    fig,ax = plt.subplots(figsize=(7,3.5))
    for prefix,ns,c,label in [('',[0,1,2,5,10],blue,'Whole-chain Kabsch'),
                              ('US',[0,1,10],orange,'US-align')]:
        missed = [sum(yes & (scores[prefix+str(n) if n or not prefix else 'US']<.8)) for n in ns]
        ax.plot(ns,missed,marker='o',color=c,label=label,ls='none' if prefix else '-')
        for n,h in zip(ns,missed):
            if n==10 and prefix:
                continue
            ax.annotate(str(h),(n,h),xytext=(7,4),textcoords='offset points',color=c)
    ax.set(xticks=[0,1,2,5,10],ylim=(-4,85),xlabel='Weight updates after the initial superposition',
           ylabel='Missed pairs out of 982')
    ax.set_title('How many qualifying pairs still score below 0.8?',loc='left')
    ax.legend(frameon=False,title='Initial superposition')
    ax.grid(axis='y',alpha=.18)
    save(fig,'updates')

if __name__=='__main__':
    scaling()
    real()
