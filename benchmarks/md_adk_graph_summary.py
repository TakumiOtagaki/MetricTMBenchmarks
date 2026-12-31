"""Summarize certified AdK threshold graphs, chronological neighborhoods and RMSD controls."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
import numpy as np

from benchmarks.md_r2454_results import maximal_cliques


def summarize(folder,passes):
    with gzip.open(folder/'adk_source_scores.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    upper={ (int(r['i']),int(r['j'])):(int(r['upper_num']),int(r['upper_den'])) for r in rows }
    precise_file=folder/'adk_source_upper.csv.gz'
    if precise_file.exists():
        with gzip.open(precise_file,'rt') as f:
            precise={(int(r['i']),int(r['j'])):(int(r['upper_num']),int(r['upper_den'])) for r in csv.DictReader(f)}
        if upper.keys()!=precise.keys():
            raise ValueError('Incomplete upper replay')
        upper=precise
    lower={(int(r['i']),int(r['j'])):(int(r['lower_num']),int(r['lower_den'])) for r in rows}
    pairs=list(lower)
    expected={(i,j) for j in range(98) for i in range(j)}
    if len(rows)!=len(expected) or set(pairs)!=expected:
        raise ValueError('The full source roster must contain all 4,753 unordered frame pairs exactly once')
    x,y=np.asarray(pairs).T
    valid=set(pairs)
    cuts={}
    for path in passes:
        with path.open() as f:
            for r in csv.DictReader(f):
                edge=(int(r['i']),int(r['j']))
                if edge not in valid:
                    raise ArithmeticError('Unknown source pair')
                tau=int(r['tau'])
                if int(r['rejected']):
                    cuts[edge]=min(tau,cuts.get(edge,100))
    rmsd=np.array([float(r['rmsd']) for r in rows])
    ranks=np.argsort(rmsd,kind='stable')
    summary=[]
    lagrows=[]
    output={}
    clique_rows=[]
    for tau in (80,90,95):
        states=np.zeros(len(pairs),dtype=np.int8)
        for k,p in enumerate(pairs):
            u,v=upper[p];a,b=lower[p]
            yes=100*a>=tau*b
            no=100*u<tau*v or cuts.get(p,101)<=tau
            if yes and no:
                raise ArithmeticError('Verified pose conflicts with an upper certificate')
            states[k]=int(yes)-int(no)
        count=np.count_nonzero(states==1)
        open_n=np.count_nonzero(states==0)
        overlap=np.count_nonzero(states[ranks[:count]]==1)
        output[tau]=states
        adj=np.eye(98,dtype=bool)
        adj[x,y]=adj[y,x]=states==1
        # Find every largest contiguous run of saved frames with all edges present.
        longest=0; runs=[]
        for a in range(98):
            b=a
            while b<97 and np.all(adj[a:b+1,b+1]):
                b+=1
            length=b-a+1
            if length>longest:
                longest=length;runs=[]
            if length==longest:
                runs.append((a,b))
        groups=maximal_cliques(x,y,states==1)
        best=max(map(len,groups),default=1)
        for g in groups:
            if len(g)==best:
                clique_rows.append((tau,best,' '.join(map(str,g))))
        sep=y-x
        rejected_lags=sep[states==-1]
        accepted_lags=sep[states==1]
        for lag in range(1,98):
            part=states[sep==lag]
            lagrows.append((tau,lag,len(part),np.sum(part==1),np.sum(part==-1),np.sum(part==0)))
        summary.append((tau,count,len(states)-count-open_n,open_n,overlap,rmsd[ranks[count-1]],
                        int(rejected_lags.min()),int(accepted_lags.max()),longest,
                        ' '.join(f'{a}-{b}' for a,b in runs),best))
    def save(name,header,data):
        with (folder/name).open('w') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(data)
    save('graph_summary.csv','tau_percent accepted rejected undecided overlap_equal_count_RMSD rmsd_cutoff_A minimum_rejected_lag maximum_accepted_lag longest_contiguous_all_pairs_group contiguous_frame_ranges largest_certified_clique',summary)
    save('frame_lags.csv','tau_percent lag total accepted rejected undecided',lagrows)
    save('largest_cliques.csv','tau_percent size zero_based_frame_ids',clique_rows)
    np.savez_compressed(folder/'labels.npz',i=x,j=y,**{f'tau_{t}':s for t,s in output.items()})
    if np.any((output[95]==1)&(output[90]!=1)) or np.any((output[90]==1)&(output[80]!=1)):
        raise ArithmeticError('Higher cutoff did not yield a nested positive graph')
    return x,y,output,lagrows


def compare_pilot(cache,folder,x,y,output):
    """Check actual pair identities, including the documented near-threshold pair."""
    from benchmarks.md_order_pilot import screen_stream, fit_open_pairs, SEED
    with np.load(cache) as z:
        coords=z['coords'].astype(np.float64)
    later,earlier=np.tril_indices(len(coords),-1)
    d=1.24*np.cbrt(coords.shape[1]-15)-1.8
    rng=np.random.default_rng(SEED)
    match=np.stack([rng.permutation(coords.shape[1]).reshape(-1,2) for _ in range(8)])
    labels,_=screen_stream(coords,np.arange(len(coords)),d,match)
    refined=fit_open_pairs(coords,d,labels)
    ids=y*(y-1)//2+x
    np.testing.assert_array_equal(x,earlier[ids])
    np.testing.assert_array_equal(y,later[ids])
    with (folder/'pilot_comparison.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('tau_percent','proven_positive','pilot_positive','intersection',
                    'certified_only','pilot_only','undecided'))
        for c,tau in enumerate((80,90,95)):
            pilot=((labels[:,c]==1)|((labels[:,c]==0)&(refined>=tau/100)))[ids]
            exact=output[tau]==1
            w.writerow((tau,exact.sum(),pilot.sum(),(exact&pilot).sum(),
                        (exact&~pilot).sum(),(~exact&pilot).sum(),(output[tau]==0).sum()))


def plot(folder,x,y,output,lagrows):
    if any((s==0).any() for s in output.values()):
        return
    colors=['#F1F2F2','#B8CFD6','#558DA5','#183F57']
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':10,'pdf.fonttype':42,
                         'axes.spines.right':False,'axes.spines.top':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(7.4,3.4),layout='constrained')
    categories=sum((output[t]==1).astype(int) for t in (80,90,95))
    raster=np.full((98,98),3)
    raster[x,y]=raster[y,x]=categories
    a.imshow(raster,origin='lower',cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,4.5),4),
             interpolation='nearest')
    a.set(xlabel='Frame',ylabel='Frame',xticks=[0,25,50,75,97],yticks=[0,25,50,75,97])
    a.set_title('A   AdK-DIMS frame pairs',loc='left')
    for cutoff,color in zip((80,90,95),('#888888','#177F90','#272D32')):
        data=[r for r in lagrows if r[0]==cutoff]
        b.plot([r[1] for r in data],[r[3]/r[2] for r in data],color=color,lw=1.65,label=f'{cutoff/100:.2f}')
    b.set(xlim=(1,97),ylim=(-.03,1.03),xlabel='Separation in saved frames',ylabel='Fraction meeting cutoff')
    b.legend(title='TM-score cutoff',frameon=False,fontsize=9,title_fontsize=9)
    b.set_title('B   Neighbors along the recorded path',loc='left')
    from matplotlib.patches import Patch
    labels=['<0.80','0.80–0.90','0.90–0.95','≥0.95']
    a.legend(handles=[Patch(facecolor=c,label=s) for c,s in zip(colors,labels)],loc='upper left',ncol=1,
             fontsize=8,frameon=True,edgecolor='none',labelspacing=.2,handlelength=1.0)
    fig.savefig(folder/'threshold_graphs.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--passes',type=Path,nargs='*',default=[])
    p.add_argument('--pilot-cache',type=Path)
    a=p.parse_args()
    result=summarize(a.folder,a.passes)
    plot(a.folder,*result)
    if a.pilot_cache:
        compare_pilot(a.pilot_cache,a.folder,*result[:3])
